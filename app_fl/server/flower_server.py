from typing import Any, Dict, List, Optional
import flwr as fl
from flwr.common import (
    Code,
    DisconnectRes,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetParametersIns,
    GetParametersRes,
    GetPropertiesIns,
    GetPropertiesRes,
    ReconnectIns,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import SimpleClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.server import Server

from app_fl.client.app_fl_client import APPFlowerClient
from app_fl.common.logging import get_fl_logger
from app_fl.server.strategy import LightGBMHybridFedStrategy

logger = get_fl_logger("FlowerServer")


class InProcessFlowerClientProxy(ClientProxy):
    """
    Flower ClientProxy adapter that bridges the official flwr.server.Server
    engine with local APPFlowerClient (NumPyClient) instances for deterministic,
    zero-port-conflict multi-bank federated execution.
    """

    def __init__(self, cid: str, numpy_client: APPFlowerClient):
        super().__init__(cid)
        self.numpy_client = numpy_client

    def get_properties(
        self,
        ins: GetPropertiesIns,
        timeout: Optional[float],
        group_id: Optional[int] = None,
    ) -> GetPropertiesRes:
        return GetPropertiesRes(
            status=Status(code=Code.OK, message="Success"),
            properties={"site_id": self.cid},
        )

    def get_parameters(
        self,
        ins: GetParametersIns,
        timeout: Optional[float],
        group_id: Optional[int] = None,
    ) -> GetParametersRes:
        ndarrays = self.numpy_client.get_parameters(ins.config)
        return GetParametersRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(ndarrays),
        )

    def fit(
        self,
        ins: FitIns,
        timeout: Optional[float],
        group_id: Optional[int] = None,
    ) -> FitRes:
        in_ndarrays = parameters_to_ndarrays(ins.parameters)
        out_ndarrays, num_examples, metrics = self.numpy_client.fit(in_ndarrays, ins.config)
        return FitRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(out_ndarrays),
            num_examples=int(num_examples),
            metrics=metrics,
        )

    def evaluate(
        self,
        ins: EvaluateIns,
        timeout: Optional[float],
        group_id: Optional[int] = None,
    ) -> EvaluateRes:
        in_ndarrays = parameters_to_ndarrays(ins.parameters)
        loss, num_examples, metrics = self.numpy_client.evaluate(in_ndarrays, ins.config)
        return EvaluateRes(
            status=Status(code=Code.OK, message="Success"),
            loss=float(loss),
            num_examples=int(num_examples),
            metrics=metrics,
        )

    def reconnect(
        self,
        ins: ReconnectIns,
        timeout: Optional[float],
        group_id: Optional[int] = None,
    ) -> DisconnectRes:
        return DisconnectRes(reason="UNKNOWN")


def run_flower_federated_rounds(
    clients: List[APPFlowerClient],
    strategy: LightGBMHybridFedStrategy,
    num_rounds: int = 1,
) -> Dict[str, Any]:
    """
    Executes N rounds of Federated Learning using the official flwr.server.Server
    and SimpleClientManager over the registered bank site clients.
    """
    client_manager = SimpleClientManager()
    for client in clients:
        proxy = InProcessFlowerClientProxy(cid=client.site_id, numpy_client=client)
        client_manager.register(proxy)
        logger.info(f"Registered bank site client '{client.site_id}' with Flower ClientManager.")

    flower_server = Server(client_manager=client_manager, strategy=strategy)
    logger.info(f"Starting Flower Server for {num_rounds} round(s) across {len(clients)} bank sites...")

    history, elapsed = flower_server.fit(num_rounds=num_rounds, timeout=300.0)

    logger.info(
        f"Flower Server completed {num_rounds} round(s) in {elapsed:.2f}s. "
        f"Active model version: {strategy.active_version}"
    )
    return {
        "elapsed_sec": round(elapsed, 4),
        "num_rounds": num_rounds,
        "active_version": strategy.active_version,
        "round_history": strategy.round_history,
        "flower_losses_centralized": history.losses_centralized,
        "flower_losses_distributed": history.losses_distributed,
        "flower_metrics_centralized": history.metrics_centralized,
        "flower_metrics_distributed_fit": history.metrics_distributed_fit,
        "flower_metrics_distributed": history.metrics_distributed,
    }


def start_grpc_flower_server(
    strategy: LightGBMHybridFedStrategy,
    server_address: str = "127.0.0.1:8088",
    num_rounds: int = 1,
) -> None:
    """Starts a standalone gRPC Flower Server for distributed network clients."""
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
