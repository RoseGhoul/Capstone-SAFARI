"""
SAFARI — NPA Phase C2.3 Flower Simulation Runtime Runner.

Executes genuine Flower 1.39 ServerApp + ClientApp instances over Flower's
InMemoryGrid, LinkStateFactory, and vce_api.run_api simulation loop using an
in-process threaded Backend (LocalSimulationBackend) that avoids the missing Ray
dependency on Windows Python 3.14 while preserving authentic Message/RecordDict
transport, isolated per-bank Context objects, and deterministic node-to-bank bindings.
"""

from collections.abc import Callable
from dataclasses import replace as dataclass_replace
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from flwr.app import Context, Message, RecordDict, UserConfig
from flwr.clientapp import ClientApp
from flwr.common.constant import (
    NUM_PARTITIONS_KEY,
    PARTITION_ID_KEY,
    RUN_ID_NUM_BYTES,
    SUPERLINK_NODE_ID,
    TASK_ID_NUM_BYTES,
)
from flwr.proto.task_pb2 import Task
from flwr.server.run_serverapp import run as run_serverapp
from flwr.server.superlink.fleet.vce import vce_api
from flwr.server.superlink.fleet.vce.backend.backend import Backend, BackendConfig
from flwr.server.superlink.fleet.vce.metrics import VceMetrics
from flwr.server.superlink.linkstate import LinkStateFactory
from flwr.server.superlink.linkstate.in_memory_linkstate import RunRecord
from flwr.server.superlink.linkstate.utils import generate_rand_int_from_bytes
from flwr.supercore.constant import FLWR_IN_MEMORY_DB_NAME, NOOP_FEDERATION_ID
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supercore.run import Run
from flwr.supercore.task_identity import TaskIdentity
from flwr.superlink.federation import NoOpFederationManager
from flwr.superlink.grid import InMemoryGrid

from npa_fl.client.dp_ledger import DPLedgerError
from npa_fl.client.flower_client import BankLocalDatasetStore, FaultInjectorFn, create_npa_client_app
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    PROTECTED_NPA_COHORT_ID,
    SIMULATED_CLIENT_IDS,
    SYNTHETIC_NPA_COHORT_ID,
    is_protected_data_location,
    normalize_dp_privacy_adjacency,
)
from npa_fl.server.flower_server import (
    create_npa_server_app,
    load_reference_booster,
    load_server_validation_data,
)
from npa_fl.server.strategy import NPAServerConfig, NPASufficientStatsStrategy


TransportInterceptorFn = Callable[
    [Message, Context, Callable[[Message, Context], Message]],
    Optional[Message],
]

_SIMULATION_RUNTIME_LOCK = threading.Lock()
_UNSET_SENTINEL = object()


class LocalSimulationBackend(Backend):
    """
    In-process Flower VCE Backend executing authentic ClientApp instances via
    vce_api.run_api without requiring Ray or TCP socket bindings.
    """

    def __init__(
        self,
        backend_config: Optional[BackendConfig] = None,
        num_workers: int = 3,
        transport_interceptor: Optional[TransportInterceptorFn] = None,
    ):
        super().__init__(backend_config or {})
        self._num_workers = int(num_workers)
        self._app: Optional[ClientApp] = None
        self._transport_interceptor = transport_interceptor

    def build(self, app_fn: Callable[[], ClientApp]) -> None:
        self._app = app_fn()

    @property
    def num_workers(self) -> int:
        return self._num_workers

    def is_worker_idle(self) -> bool:
        return True

    def terminate(self) -> None:
        self._app = None

    def process_message(
        self,
        message: Message,
        context: Context,
    ) -> Tuple[Message, Context]:
        if self._app is None:
            raise RuntimeError("LocalSimulationBackend.build() must be called before process_message().")

        def _invoke(m: Message, c: Context) -> Message:
            return self._app(message=m, context=c)  # type: ignore[misc]

        if self._transport_interceptor is not None:
            reply = self._transport_interceptor(message, context, _invoke)
            if reply is None:
                # Simulate silent client drop / timeout by withholding reply until f_stop
                raise TimeoutError(
                    f"Simulated client drop for client_id={context.node_config.get('client_id')}."
                )
        else:
            reply = _invoke(message, context)

        return reply, context


def run_npa_flower_simulation(
    server_config: NPAServerConfig,
    checkpoint_dir: Optional[str] = None,
    resume_from_checkpoint: bool = False,
    models_dir: str = str(C2_1_MODELS_DIR),
    data_dir: str = str(C2_1_RESULTS_DIR),
    fault_injector: Optional[FaultInjectorFn] = None,
    transport_interceptor: Optional[TransportInterceptorFn] = None,
    client_data_overrides: Optional[Dict[str, Tuple[pd.DataFrame, np.ndarray]]] = None,
    val_data_override: Optional[Tuple[pd.DataFrame, np.ndarray]] = None,
    enforce_ownership_counts: bool = True,
    max_workers: int = 3,
    lock_timeout_sec: Optional[float] = None,
    protected_cohort_id: Optional[str] = None,
    allow_protected_pool_dp: Optional[bool] = None,
    client_dp_runtime_cfg: Optional[Dict[str, Any]] = None,
    protected_execution_context: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs a complete multi-round Flower 1.39 simulation of the three-bank NPA federation.

    Concurrency note:
      Flower 1.39 VCE uses process-global mutable class attributes on ``TaskIdentity``
      (``task_id``, ``run_id``, ``node_id``). Concurrent in-process calls are therefore
      serialized via ``_SIMULATION_RUNTIME_LOCK`` (controlled by ``lock_timeout_sec``),
      and previous ``TaskIdentity`` values are always restored in a ``finally`` block.

    Enforces:
      - Stable logical mapping from partition-id -> client_1 / client_2 / client_3.
      - Server accesses ONLY initial/checkpoint model and X_val/y_val.
      - Clients load ONLY their assigned X_client_<k>/y_client_<k> splits.
      - Optional checkpointing and restart recovery.
    """
    acquired = (
        _SIMULATION_RUNTIME_LOCK.acquire()
        if lock_timeout_sec is None
        else _SIMULATION_RUNTIME_LOCK.acquire(timeout=float(lock_timeout_sec))
    )
    if not acquired:
        raise TimeoutError(
            f"Could not acquire NPA Flower simulation runtime lock within {lock_timeout_sec}s; "
            "concurrent in-process simulations are serialized due to Flower TaskIdentity state."
        )

    prev_identity: Dict[str, Any] = {}
    for attr in ("task_id", "run_id", "node_id"):
        try:
            prev_identity[attr] = getattr(TaskIdentity, attr)
        except Exception:
            prev_identity[attr] = None

    try:
        # F-C24B1-01 & C2.4B-2P-R2: Enforce held-out data, model provenance & cryptographic auth BEFORE disk loads.
        from npa_fl.common.governance import (
            validate_authorized_training_data_dir,
            verify_protected_execution_context,
        )

        if client_data_overrides is None:
            validate_authorized_training_data_dir(data_dir, allow_synthetic_fixture=False)
        validate_authorized_training_data_dir(models_dir, allow_synthetic_fixture=False)

        if client_dp_runtime_cfg is not None and client_dp_runtime_cfg.get("authenticated_policy_attestation") is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Unsigned authenticated_policy_attestation dicts are forbidden; pass VerifiedProtectedExecutionContext.",
            )

        gov_ctx = protected_execution_context or (
            client_dp_runtime_cfg.get("protected_execution_context") if client_dp_runtime_cfg is not None else None
        )
        is_prot_disk = bool(client_data_overrides is None and is_protected_data_location(data_dir))
        is_prot_target = bool(protected_cohort_id == PROTECTED_NPA_COHORT_ID or is_prot_disk or gov_ctx is not None)

        if is_prot_disk and protected_cohort_id not in (None, PROTECTED_NPA_COHORT_ID):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Protected data_dir {data_dir!r} cannot run under cohort_id={protected_cohort_id!r}.",
            )

        if is_prot_target:
            if not server_config.dp_enabled:
                raise DPLedgerError(
                    "ERR_DP_NON_PRIVATE_FORBIDDEN",
                    "Non-private FL simulation on protected NPA cohort/data is unconditionally forbidden.",
                )
            if (protected_cohort_id == PROTECTED_NPA_COHORT_ID or is_prot_disk) and allow_protected_pool_dp is False:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "Protected partition execution is blocked (allow_protected_pool_dp=False).",
                )
            if server_config.model_name != "NPA_REF_LGBM_50":
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected Pilot-B forbids model_name={server_config.model_name!r}; only NPA_REF_LGBM_50 is allowed.",
                )
            run_id_cand = (
                str((client_dp_runtime_cfg or {}).get("run_id") or server_config.dp_run_id or "")
                or None
            )
            camp_dir_cand = (client_dp_runtime_cfg or {}).get("campaign_ledger_dir")
            gov_ctx = verify_protected_execution_context(
                gov_ctx,
                expected_run_id=run_id_cand,
                expected_model_name=server_config.model_name,
                expected_dp_adjacency=server_config.dp_privacy_adjacency,
                expected_target_epsilon=server_config.dp_target_epsilon,
                expected_delta=server_config.dp_delta,
                expected_campaign_ledger_dir=camp_dir_cand,
                expected_data_path=(data_dir if client_data_overrides is None else None),
                expected_ledger_cohort_id=(
                    PROTECTED_NPA_COHORT_ID
                    if (is_prot_disk or protected_cohort_id == PROTECTED_NPA_COHORT_ID)
                    else protected_cohort_id
                ),
                require_ledgers_ready=True,
                verify_registry=True,
            )

        ckpt_mgr = NPACheckpointManager(checkpoint_dir) if checkpoint_dir else None
        resumed_consecutive_rejections = 0

        if resume_from_checkpoint:
            if ckpt_mgr is None:
                raise ValueError("checkpoint_dir must be provided when resume_from_checkpoint=True.")
            initial_booster, ckpt_meta, ckpt_state = ckpt_mgr.load_latest_accepted_checkpoint()
            resumed_consecutive_rejections = int(ckpt_state.get("consecutive_rejections", 0))
            provenance = {
                "resumed_from_checkpoint": True,
                "resumed_round_id": int(ckpt_meta["round_id"]),
                "resumed_model_version": str(ckpt_meta["model_version"]),
                "next_expected_round_id": int(ckpt_state["next_expected_round_id"]),
                "resumed_consecutive_rejections": resumed_consecutive_rejections,
            }
            effective_cfg = dataclass_replace(
                server_config,
                start_round_id=int(ckpt_state["next_expected_round_id"]),
            )
        else:
            initial_booster, provenance = load_reference_booster(
                server_config.model_name, models_dir=models_dir
            )
            provenance["resumed_from_checkpoint"] = False
            effective_cfg = server_config

        if val_data_override is not None:
            X_val, y_val = val_data_override
        else:
            X_val, y_val = load_server_validation_data(results_dir=data_dir)

        client_ids = tuple(effective_cfg.allowed_client_ids)
        num_clients = len(client_ids)

        state_factory = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME, NoOpFederationManager(), ObjectStoreFactory()
        )
        state = state_factory.state()
        run_id = generate_rand_int_from_bytes(RUN_ID_NUM_BYTES)
        task_id = generate_rand_int_from_bytes(TASK_ID_NUM_BYTES)
        run = Run.create_empty(run_id=run_id)
        run.primary_task_id = task_id
        run.federation_id = NOOP_FEDERATION_ID

        TaskIdentity.task_id = 1
        TaskIdentity.run_id = run_id
        TaskIdentity.node_id = SUPERLINK_NODE_ID

        state.run_ids[run_id] = RunRecord(run=run)
        state.task_store[task_id] = Task(task_id=task_id, run_id=run_id)

        nodes_mapping = vce_api._register_nodes(num_nodes=num_clients, state_factory=state_factory)
        node_info_stores = vce_api._register_node_info_stores(
            nodes_mapping=nodes_mapping, run=run, app_dir=None
        )

        # Bind stable explicit bank IDs to SuperNode IDs and update node Context configs
        node_to_client_id: Dict[int, str] = {}
        for node_id, partition_id in nodes_mapping.items():
            cid = client_ids[int(partition_id)]
            node_to_client_id[int(node_id)] = cid
            ctx = node_info_stores[node_id].retrieve_context(run_id=run_id)
            ctx.node_config = UserConfig(
                {
                    PARTITION_ID_KEY: int(partition_id),
                    NUM_PARTITIONS_KEY: int(num_clients),
                    "client_id": cid,
                }
            )
            node_info_stores[node_id].update_context(run_id=run_id, context=ctx)

        data_store = BankLocalDatasetStore(
            data_dir=data_dir,
            enforce_ownership_counts=enforce_ownership_counts,
            client_data_overrides=client_data_overrides,
            protected_cohort_id=protected_cohort_id,
            allow_protected_pool_dp=allow_protected_pool_dp,
            allow_nonprivate_on_protected_pool=effective_cfg.allow_nonprivate_on_protected_pool,
            protected_execution_context=gov_ctx,
        )
        eff_client_dp_cfg: Optional[Dict[str, Any]] = (
            dict(client_dp_runtime_cfg) if client_dp_runtime_cfg is not None else None
        )
        if gov_ctx is not None:
            if eff_client_dp_cfg is None:
                eff_client_dp_cfg = {}
            eff_client_dp_cfg["protected_execution_context"] = gov_ctx
        if effective_cfg.dp_enabled:
            caller_supplied_dp_cfg = client_dp_runtime_cfg is not None
            if eff_client_dp_cfg is None:
                eff_client_dp_cfg = {}
            if checkpoint_dir is not None:
                eff_client_dp_cfg.setdefault(
                    "campaign_ledger_dir", str(Path(checkpoint_dir) / "dp_campaign_ledgers")
                )
                eff_client_dp_cfg.setdefault(
                    "run_ledger_dir", str(Path(checkpoint_dir) / "dp_run_ledgers")
                )
            eff_client_dp_cfg.setdefault("protected_cohort_id", data_store.protected_cohort_id)
            eff_client_dp_cfg.setdefault("run_id", effective_cfg.dp_run_id or effective_cfg.model_name)
            if allow_protected_pool_dp is not None:
                eff_client_dp_cfg.setdefault("allow_protected_pool_dp", bool(allow_protected_pool_dp))
            # Only inject default synthetic caps when caller omitted client_dp_runtime_cfg on synthetic data.
            if (
                not caller_supplied_dp_cfg
                and (client_data_overrides is not None or not is_protected_data_location(data_dir))
                and data_store.protected_cohort_id != PROTECTED_NPA_COHORT_ID
            ):
                eff_client_dp_cfg.setdefault("campaign_mode", "capped_campaign")
                adj_norm = normalize_dp_privacy_adjacency(effective_cfg.dp_privacy_adjacency)
                if adj_norm == "add_remove":
                    eff_client_dp_cfg.setdefault(
                        "campaign_epsilon_add_remove_cap", float(effective_cfg.dp_target_epsilon)
                    )
                else:
                    eff_client_dp_cfg.setdefault(
                        "campaign_epsilon_replacement_cap", float(effective_cfg.dp_target_epsilon)
                    )
        elif (
            protected_cohort_id is not None
            or effective_cfg.allow_nonprivate_on_protected_pool is not None
        ):
            if eff_client_dp_cfg is None:
                eff_client_dp_cfg = {}
            if protected_cohort_id is not None:
                eff_client_dp_cfg.setdefault("protected_cohort_id", str(protected_cohort_id))
            if effective_cfg.allow_nonprivate_on_protected_pool is not None:
                eff_client_dp_cfg.setdefault(
                    "allow_nonprivate_on_protected_pool",
                    bool(effective_cfg.allow_nonprivate_on_protected_pool),
                )
        client_app = create_npa_client_app(
            data_store=data_store,
            fault_injector=fault_injector,
            dp_runtime_cfg=eff_client_dp_cfg,
        )

        strategy = NPASufficientStatsStrategy(
            config=effective_cfg,
            initial_booster=initial_booster,
            X_val=X_val,
            y_val=y_val,
            node_to_client_id=node_to_client_id,
            checkpoint_manager=ckpt_mgr,
            reference_provenance=provenance,
        )
        if resume_from_checkpoint:
            strategy.consecutive_rejections = resumed_consecutive_rejections
        output_holder: Dict[str, Any] = {}
        server_app = create_npa_server_app(strategy=strategy, output_holder=output_holder)

        grid = InMemoryGrid(state_factory=state_factory, pull_interval=0.01)
        grid.set_run(run)

        f_stop = threading.Event()
        err_queue: Queue[BaseException] = Queue()

        def _run_server_thread() -> None:
            try:
                server_ctx = Context(
                    run_id=run_id,
                    node_id=0,
                    node_config=UserConfig(),
                    state=RecordDict(),
                    run_config=UserConfig(),
                )
                run_serverapp(
                    grid=grid,
                    context=server_ctx,
                    server_app_dir="",
                    loaded_server_app=server_app,
                )
            except BaseException as exc:  # pragma: no cover - surfaced explicitly below
                err_queue.put(exc)
            finally:
                f_stop.set()

        server_th = threading.Thread(target=_run_server_thread, daemon=True)
        server_th.start()

        metrics = VceMetrics()
        vce_api.run_api(
            app_fn=lambda: client_app,
            backend_fn=lambda: LocalSimulationBackend(
                num_workers=max_workers,
                transport_interceptor=transport_interceptor,
            ),
            nodes_mapping=nodes_mapping,
            state_factory=state_factory,
            node_info_stores=node_info_stores,
            f_stop=f_stop,
            metrics=metrics,
        )
        server_th.join(timeout=10.0)

        try:
            err = err_queue.get_nowait()
            raise RuntimeError(f"Flower ServerApp raised an exception: {err}") from err
        except Empty:
            pass

        summary = dict(output_holder["run_summary"])
        summary["flower_runtime"] = {
            "flwr_api": "flwr.serverapp.ServerApp + flwr.clientapp.ClientApp (Message/RecordDict API)",
            "grid": "flwr.superlink.grid.InMemoryGrid",
            "backend": "LocalSimulationBackend (vce_api.run_api)",
            "node_to_client_id": {str(k): v for k, v in node_to_client_id.items()},
            "clients_loaded_in_store": list(data_store.loaded_client_ids()),
        }
        return summary
    finally:
        try:
            for attr, prev_val in prev_identity.items():
                if prev_val is not None:
                    setattr(TaskIdentity, attr, prev_val)
                else:
                    setattr(TaskIdentity, f"_{attr}", None)
        finally:
            _SIMULATION_RUNTIME_LOCK.release()
