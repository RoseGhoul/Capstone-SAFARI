"""
SAFARI — NPA Non-Private Optimization Diagnostics & One-Step Leaf Update Engine.

Implements server-side global sufficient-statistics diagnostics (using npa_fl.common.leaf_interface),
multi-tree Newton-step stability analysis, cross-tree Hessian interaction measurement,
and controlled in-memory single-step Booster leaf updates for Phase C2.2 validation.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from npa_fl.client.local_trainer import (
    LocalLeafStatistics,
    compute_weighted_logistic_derivatives,
    stable_sigmoid,
    validate_binary_targets,
    weighted_logistic_loss,
)
from npa_fl.common.config import (
    DEFAULT_BASE_ETA,
    DEFAULT_DP_BASE_ETA,
    DEFAULT_DP_HESS_FLOOR,
    DEFAULT_DP_L2_REG,
    DEFAULT_DP_MAX_ABS_LEAF_DELTA,
    DEFAULT_L2_REG,
    DEFAULT_MAX_ABS_LEAF_DELTA,
    REFERENCE_SCALE_POS_WEIGHT,
    SIMULATED_CLIENT_IDS,
    UNSET_CONFIG_VALUE,
    resolve_optimizer_defaults,
)
from npa_fl.common.leaf_interface import (
    aggregate_leaf_sufficient_statistics,
    apply_leaf_delta_to_booster_copy,
    compute_booster_topology_fingerprint,
    compute_model_version,
    extract_booster,
    flatten_leaf_matrix,
    inspect_ensemble_topology,
    verify_booster_topology_invariance,
)
from npa_fl.common.payload_validator import (
    build_expected_payload_spec,
    validate_round_payload_batch,
)


@dataclass(frozen=True)
class StepDiagnosticResult:
    """Measured objective and margin-shift stability metrics for a candidate global step."""

    label: str
    base_eta: float
    normalize_by_trees: bool
    effective_step_size: float
    l2_reg: float
    max_abs_leaf_delta_cap: Optional[float]
    max_abs_leaf_delta: float
    mean_abs_leaf_delta: float
    directional_derivative: float
    diag_quadratic_term: float
    full_quadratic_term: float
    cross_tree_hessian_ratio: float
    predicted_newton_gain_pct: float
    weighted_loss_before: float
    weighted_loss_after: float
    weighted_loss_delta: float
    weighted_loss_improved: bool
    max_abs_margin_shift: float
    mean_abs_margin_shift: float
    median_abs_margin_shift: float
    p99_abs_margin_shift: float
    nonfinite_count: int
    max_unclipped_abs_leaf_delta: float = 0.0
    num_clipped_leaves: int = 0
    fraction_clipped_leaves: float = 0.0


def apply_leaf_delta_trust_region(
    raw_delta_v: np.ndarray,
    max_abs_leaf_delta_cap: Optional[float],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies a symmetric elementwise trust-region cap [-cap, +cap] to leaf updates
    and reports clipping diagnostics. Note: bounding individual leaf steps improves
    numerical safety against extreme tail overshoots, NOT global monotonic descent.
    """
    dv = np.asarray(raw_delta_v, dtype=np.float64)
    if dv.ndim != 1 or not np.all(np.isfinite(dv)):
        raise ValueError("raw_delta_v must be a finite 1D array.")
    total_leaves = len(dv)
    max_unclipped = float(np.max(np.abs(dv))) if total_leaves > 0 else 0.0

    if max_abs_leaf_delta_cap is None:
        return dv.copy(), {
            "max_abs_leaf_delta_cap": None,
            "max_unclipped_abs_leaf_delta": max_unclipped,
            "max_abs_leaf_delta": max_unclipped,
            "num_clipped_leaves": 0,
            "fraction_clipped_leaves": 0.0,
        }

    if isinstance(max_abs_leaf_delta_cap, bool) or not isinstance(
        max_abs_leaf_delta_cap, (int, float, np.number)
    ):
        raise ValueError(f"max_abs_leaf_delta_cap must be finite > 0, got {type(max_abs_leaf_delta_cap)}")
    cap = float(max_abs_leaf_delta_cap)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"max_abs_leaf_delta_cap must be finite > 0, got {max_abs_leaf_delta_cap}")

    clipped_mask = np.abs(dv) > cap
    num_clipped = int(np.sum(clipped_mask))
    clipped_dv = np.clip(dv, -cap, cap)
    return clipped_dv, {
        "max_abs_leaf_delta_cap": cap,
        "max_unclipped_abs_leaf_delta": max_unclipped,
        "max_abs_leaf_delta": float(np.max(np.abs(clipped_dv))) if total_leaves > 0 else 0.0,
        "num_clipped_leaves": num_clipped,
        "fraction_clipped_leaves": float(num_clipped / total_leaves) if total_leaves > 0 else 0.0,
    }


def compute_margin_shifts_from_leaf_deltas(
    flat_leaf_matrix: np.ndarray,
    delta_v: np.ndarray,
) -> np.ndarray:
    """
    Computes per-sample additive ensemble margin shifts:
        delta_z_i = sum_{t=1}^T delta_v[flat_leaf_matrix[i, t]]
    """
    dv = np.asarray(delta_v, dtype=np.float64)
    return np.sum(dv[flat_leaf_matrix], axis=1, dtype=np.float64)


def evaluate_weighted_loss_summary(
    raw_margins: np.ndarray,
    y: np.ndarray,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
) -> Dict[str, float]:
    """Computes total and weight-normalized binary logistic loss."""
    y_f = validate_binary_targets(y, expected_len=len(raw_margins))
    losses = weighted_logistic_loss(raw_margins, y_f, scale_pos_weight=scale_pos_weight)
    weights = np.where(y_f == 1.0, float(scale_pos_weight), 1.0)
    w_sum = float(np.sum(weights, dtype=np.float64))
    loss_sum = float(np.sum(losses, dtype=np.float64))
    return {
        "weighted_loss_sum": loss_sum,
        "weighted_loss_mean": float(loss_sum / w_sum) if w_sum > 0.0 else 0.0,
        "weight_sum": w_sum,
    }


def diagnose_candidate_step(
    client_stats: List[LocalLeafStatistics],
    raw_margins_pool: np.ndarray,
    y_pool: np.ndarray,
    flat_leaf_matrix_pool: np.ndarray,
    topology: Dict[str, Any],
    base_eta: float,
    l2_reg: float = 10.0,
    normalize_by_trees: bool = True,
    max_abs_leaf_delta_cap: Optional[float] = None,
    label: Optional[str] = None,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    validation_mode: str = "exact",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StepDiagnosticResult]:
    """
    Aggregates sufficient statistics across clients and evaluates multi-tree
    second-order Taylor, directional-derivative, margin-shift, clipping, and
    exact training-loss behavior.
    """
    num_trees = int(topology["num_trees"])
    effective_step = float(base_eta) / float(num_trees) if normalize_by_trees else float(base_eta)

    G_global, H_global, raw_delta_v = aggregate_leaf_sufficient_statistics(
        client_grad_sums=[cs.grad_sums for cs in client_stats],
        client_hess_sums=[cs.hess_sums for cs in client_stats],
        l2_reg=l2_reg,
        step_size=effective_step,
        validation_mode=validation_mode,
    )

    delta_v, clip_diag = apply_leaf_delta_trust_region(raw_delta_v, max_abs_leaf_delta_cap)

    delta_z = compute_margin_shifts_from_leaf_deltas(flat_leaf_matrix_pool, delta_v)
    new_margins = raw_margins_pool + delta_z

    nonfinite_count = int(np.sum(~np.isfinite(new_margins)))
    loss_before = evaluate_weighted_loss_summary(raw_margins_pool, y_pool, scale_pos_weight)["weighted_loss_mean"]
    loss_after = (
        float("nan")
        if nonfinite_count > 0
        else evaluate_weighted_loss_summary(new_margins, y_pool, scale_pos_weight)["weighted_loss_mean"]
    )

    # Exact gradient directional derivative & diagonal vs full Hessian quadratic terms
    _, _, hess_i = compute_weighted_logistic_derivatives(
        raw_margins_pool, y_pool, scale_pos_weight=scale_pos_weight
    )
    directional_deriv = float(np.dot(G_global, delta_v))
    diag_quad = float(np.sum(H_global * (delta_v ** 2), dtype=np.float64))
    full_quad = float(np.sum(hess_i * (delta_z ** 2), dtype=np.float64))
    hess_ratio = float(full_quad / diag_quad) if diag_quad > 1e-18 else 0.0

    abs_dz = np.abs(delta_z)
    diag = StepDiagnosticResult(
        label=label or (f"eta={base_eta}/T (eff={effective_step:.6f})" if normalize_by_trees else f"eff={effective_step:.6f}"),
        base_eta=float(base_eta),
        normalize_by_trees=bool(normalize_by_trees),
        effective_step_size=float(effective_step),
        l2_reg=float(l2_reg),
        max_abs_leaf_delta_cap=clip_diag["max_abs_leaf_delta_cap"],
        max_abs_leaf_delta=clip_diag["max_abs_leaf_delta"],
        mean_abs_leaf_delta=float(np.mean(np.abs(delta_v))),
        directional_derivative=directional_deriv,
        diag_quadratic_term=diag_quad,
        full_quadratic_term=full_quad,
        cross_tree_hessian_ratio=hess_ratio,
        predicted_newton_gain_pct=float(100.0 * (diag_quad / full_quad)) if full_quad > 1e-18 else 0.0,
        weighted_loss_before=loss_before,
        weighted_loss_after=loss_after,
        weighted_loss_delta=float(loss_after - loss_before) if np.isfinite(loss_after) else float("nan"),
        weighted_loss_improved=bool(np.isfinite(loss_after) and (loss_after < loss_before)),
        max_abs_margin_shift=float(np.max(abs_dz)),
        mean_abs_margin_shift=float(np.mean(abs_dz)),
        median_abs_margin_shift=float(np.median(abs_dz)),
        p99_abs_margin_shift=float(np.percentile(abs_dz, 99.0)),
        nonfinite_count=nonfinite_count,
        max_unclipped_abs_leaf_delta=clip_diag["max_unclipped_abs_leaf_delta"],
        num_clipped_leaves=clip_diag["num_clipped_leaves"],
        fraction_clipped_leaves=clip_diag["fraction_clipped_leaves"],
    )
    return G_global, H_global, delta_v, diag


def evaluate_model_validation_metrics(
    model_or_booster: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
) -> Dict[str, Any]:
    """
    Evaluates a LightGBM model or Booster on a validation split cleanly using raw margins
    for threshold-invariant discrimination (ROC-AUC, PR-AUC) and weighted log-loss.
    Note: Raw probabilities reflect class-weighted training scores, NOT calibrated defaults.
    """
    booster = extract_booster(model_or_booster)
    y_v = validate_binary_targets(y_val, expected_len=len(X_val))
    raw_scores = np.asarray(booster.predict(X_val, raw_score=True), dtype=np.float64)
    nonfinite = int(np.sum(~np.isfinite(raw_scores)))
    if nonfinite > 0:
        raise RuntimeError(f"Non-finite predictions on validation set: {nonfinite}")
    probs = stable_sigmoid(raw_scores)
    loss_stats = evaluate_weighted_loss_summary(raw_scores, y_v, scale_pos_weight=scale_pos_weight)

    return {
        "roc_auc": float(roc_auc_score(y_v, probs)),
        "pr_auc": float(average_precision_score(y_v, probs)),
        "raw_mean_score": float(np.mean(probs)),
        "weighted_log_loss_mean": float(loss_stats["weighted_loss_mean"]),
        "nonfinite_outputs": nonfinite,
        "raw_margin_min": float(np.min(raw_scores)),
        "raw_margin_max": float(np.max(raw_scores)),
    }


def apply_and_verify_one_step_update(
    reference_model: Any,
    client_stats: List[LocalLeafStatistics],
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    effective_step_size: float,
    l2_reg: float = 10.0,
    max_abs_leaf_delta_cap: Optional[float] = None,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    validation_mode: str = "exact",
) -> Tuple[Any, Dict[str, Any]]:
    """
    Executes one controlled global leaf update on a deep copy of reference_model,
    verifying topology invariance, margin shift reconstruction accuracy, clipping diagnostics,
    and validation metrics before and after the update without modifying reference_model.
    """
    ref_booster = extract_booster(reference_model)
    topo = inspect_ensemble_topology(ref_booster)

    G_global, H_global, raw_delta_v = aggregate_leaf_sufficient_statistics(
        client_grad_sums=[cs.grad_sums for cs in client_stats],
        client_hess_sums=[cs.hess_sums for cs in client_stats],
        l2_reg=l2_reg,
        step_size=effective_step_size,
        validation_mode=validation_mode,
    )
    delta_v, clip_diag = apply_leaf_delta_trust_region(raw_delta_v, max_abs_leaf_delta_cap)

    updated_booster, leaf_audit = apply_leaf_delta_to_booster_copy(
        ref_booster, delta_v=delta_v, topology=topo
    )

    # Verify exact margin reconstruction on X_val: raw_after == raw_before + sum_t delta_v[leaf_t(x)]
    raw_before_val = np.asarray(ref_booster.predict(X_val, raw_score=True), dtype=np.float64)
    raw_after_val = np.asarray(updated_booster.predict(X_val, raw_score=True), dtype=np.float64)
    val_leaf_matrix = np.asarray(ref_booster.predict(X_val, pred_leaf=True), dtype=np.int64)
    val_flat_leaves = flatten_leaf_matrix(val_leaf_matrix, topo)
    expected_delta_z_val = compute_margin_shifts_from_leaf_deltas(val_flat_leaves, delta_v)
    actual_delta_z_val = raw_after_val - raw_before_val
    max_margin_recon_err = float(np.max(np.abs(actual_delta_z_val - expected_delta_z_val)))
    if max_margin_recon_err > 1e-10:
        raise RuntimeError(
            f"Validation margin shift reconstruction mismatch: max_err={max_margin_recon_err:.3e}"
        )

    baseline_val_metrics = evaluate_model_validation_metrics(
        ref_booster, X_val, y_val, scale_pos_weight=scale_pos_weight
    )
    updated_val_metrics = evaluate_model_validation_metrics(
        updated_booster, X_val, y_val, scale_pos_weight=scale_pos_weight
    )

    summary = {
        "num_trees": int(topo["num_trees"]),
        "total_leaves": int(topo["total_leaves"]),
        "effective_step_size": float(effective_step_size),
        "l2_reg": float(l2_reg),
        "max_abs_leaf_delta_cap": clip_diag["max_abs_leaf_delta_cap"],
        "clipping_audit": clip_diag,
        "leaf_audit": leaf_audit,
        "global_grad_l2": float(np.linalg.norm(G_global)),
        "global_hess_sum": float(np.sum(H_global)),
        "max_val_margin_reconstruction_error": max_margin_recon_err,
        "val_margin_shift": {
            "max_abs": float(np.max(np.abs(actual_delta_z_val))),
            "mean_abs": float(np.mean(np.abs(actual_delta_z_val))),
            "median_abs": float(np.median(np.abs(actual_delta_z_val))),
        },
        "baseline_val_metrics": baseline_val_metrics,
        "updated_val_metrics": updated_val_metrics,
    }
    return updated_booster, summary


ALLOWED_EVAL_DATASET_ROLES = (
    "simulation_pooled_train_diagnostic",
    "server_validation_monitor",
)


@dataclass(frozen=True)
class CandidateStepConfig:
    """
    Configuration for research-only candidate-step evaluation, trust-region clamping,
    and rollback protection. Note: checking weighted loss on validation or simulation
    pooled data acts as an operational stability safeguard, NOT a global proof of
    monotonic training-loss descent.
    """

    base_eta: Optional[float] = None
    normalize_by_trees: Optional[bool] = None
    l2_reg: Optional[float] = None
    max_abs_leaf_delta_cap: Any = UNSET_CONFIG_VALUE
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT
    validation_mode: str = "exact"
    loss_increase_tolerance: float = 0.0
    max_allowed_abs_margin_shift: Optional[float] = None
    eval_dataset_role: str = "simulation_pooled_train_diagnostic"
    expected_round_id: Optional[int] = None
    allowed_client_ids: Tuple[str, ...] = SIMULATED_CLIENT_IDS
    hess_floor: Optional[float] = None
    dp_enabled: bool = False
    privacy_minimal_mode: bool = False

    def __post_init__(self) -> None:
        resolved = resolve_optimizer_defaults(
            dp_enabled=bool(self.dp_enabled),
            base_eta=self.base_eta,
            normalize_by_trees=self.normalize_by_trees,
            l2_reg=self.l2_reg,
            max_abs_leaf_delta_cap=self.max_abs_leaf_delta_cap,
            hess_floor=self.hess_floor,
        )
        object.__setattr__(self, "base_eta", resolved["base_eta"])
        object.__setattr__(self, "normalize_by_trees", resolved["normalize_by_trees"])
        object.__setattr__(self, "l2_reg", resolved["l2_reg"])
        object.__setattr__(self, "max_abs_leaf_delta_cap", resolved["max_abs_leaf_delta_cap"])
        object.__setattr__(self, "hess_floor", resolved["hess_floor"])
        if self.dp_enabled:
            if self.validation_mode == "exact":
                object.__setattr__(self, "validation_mode", "dp_noisy")
            if self.validation_mode != "dp_noisy":
                raise ValueError(
                    f"DP evaluation requires validation_mode='dp_noisy', got {self.validation_mode!r}."
                )
            object.__setattr__(self, "privacy_minimal_mode", True)


def make_dp_candidate_step_config(
    *,
    base_eta: float = DEFAULT_DP_BASE_ETA,
    normalize_by_trees: bool = True,
    l2_reg: float = DEFAULT_DP_L2_REG,
    max_abs_leaf_delta_cap: Optional[float] = DEFAULT_DP_MAX_ABS_LEAF_DELTA,
    hess_floor: float = DEFAULT_DP_HESS_FLOOR,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    loss_increase_tolerance: float = 0.0,
    max_allowed_abs_margin_shift: Optional[float] = None,
    eval_dataset_role: str = "server_validation_monitor",
    expected_round_id: Optional[int] = None,
    allowed_client_ids: Tuple[str, ...] = SIMULATED_CLIENT_IDS,
) -> CandidateStepConfig:
    """Constructs the canonical frozen C2.4B Mechanism A DP CandidateStepConfig."""
    return CandidateStepConfig(
        base_eta=float(base_eta),
        normalize_by_trees=bool(normalize_by_trees),
        l2_reg=float(l2_reg),
        max_abs_leaf_delta_cap=max_abs_leaf_delta_cap,
        scale_pos_weight=float(scale_pos_weight),
        validation_mode="dp_noisy",
        loss_increase_tolerance=float(loss_increase_tolerance),
        max_allowed_abs_margin_shift=max_allowed_abs_margin_shift,
        eval_dataset_role=eval_dataset_role,
        expected_round_id=expected_round_id,
        allowed_client_ids=allowed_client_ids,
        hess_floor=float(hess_floor),
        dp_enabled=True,
        privacy_minimal_mode=True,
    )


@dataclass(frozen=True)
class CandidateStepResult:
    """Structured acceptance/rollback audit outcome for one candidate update step."""

    accepted: bool
    rejection_reasons: List[str] = field(default_factory=list)
    model_changed: bool = False
    reference_model_version: str = ""
    resulting_model_version: str = ""
    topology_fingerprint: str = ""
    topology_invariant: bool = False
    num_trees: int = 0
    total_leaves: int = 0
    effective_step_size: float = 0.0
    l2_reg: float = 0.0
    eval_dataset_role: str = "simulation_pooled_train_diagnostic"
    max_abs_leaf_delta_cap: Optional[float] = None
    max_unclipped_abs_leaf_delta: float = 0.0
    max_abs_leaf_delta: float = 0.0
    num_clipped_leaves: int = 0
    fraction_clipped_leaves: float = 0.0
    max_abs_margin_shift: float = 0.0
    mean_abs_margin_shift: float = 0.0
    median_abs_margin_shift: float = 0.0
    p99_abs_margin_shift: float = 0.0
    nonfinite_predictions: int = 0
    weighted_loss_before: float = 0.0
    weighted_loss_after: float = 0.0
    weighted_loss_delta: float = 0.0
    is_monotonic_descent_guaranteed: bool = False
    hess_floor: float = 0.0
    dp_enabled: bool = False


def evaluate_and_accept_candidate_step(
    reference_model: Any,
    client_stats_or_payloads: Sequence[Union[LocalLeafStatistics, Dict[str, Any]]],
    X_diag: pd.DataFrame,
    y_diag: np.ndarray,
    config: Optional[CandidateStepConfig] = None,
) -> Tuple[Any, CandidateStepResult]:
    """
    Research-only safe candidate-step evaluation and rollback harness:
      1. Snapshots immutable incoming reference_model (never mutated in-place).
      2. Optionally enforces full round/model_version/topology payload validation.
      3. Computes aggregated leaf update with optional trust-region delta clamping.
      4. Applies update strictly to a deep Booster copy.
      5. Verifies exact structural topology invariance.
      6. Verifies finite predictions on X_diag.
      7. Measures margin shifts and weighted objective delta on explicit X_diag/y_diag.
      8. Accepts or rejects candidate against explicit safety rules; rejects preserve
         the original immutable model snapshot unchanged.
    """
    import lightgbm as lgb

    cfg = config or CandidateStepConfig()
    if cfg.dp_enabled:
        resolved = resolve_optimizer_defaults(
            dp_enabled=True,
            base_eta=cfg.base_eta,
            normalize_by_trees=cfg.normalize_by_trees,
            l2_reg=cfg.l2_reg,
            max_abs_leaf_delta_cap=cfg.max_abs_leaf_delta_cap,
            hess_floor=cfg.hess_floor,
        )
        updates: Dict[str, Any] = {}
        for k, v in resolved.items():
            if getattr(cfg, k) != v:
                updates[k] = v
        if cfg.validation_mode == "exact":
            updates["validation_mode"] = "dp_noisy"
        if not cfg.privacy_minimal_mode:
            updates["privacy_minimal_mode"] = True
        if updates:
            cfg = replace(cfg, **updates)
        if cfg.validation_mode != "dp_noisy":
            raise ValueError(f"DP evaluation requires validation_mode='dp_noisy', got {cfg.validation_mode!r}.")
    if cfg.eval_dataset_role not in ALLOWED_EVAL_DATASET_ROLES:
        raise ValueError(
            f"Invalid eval_dataset_role '{cfg.eval_dataset_role}'; expected one of {ALLOWED_EVAL_DATASET_ROLES}."
        )
    if (
        isinstance(cfg.loss_increase_tolerance, bool)
        or not np.isfinite(cfg.loss_increase_tolerance)
        or cfg.loss_increase_tolerance < 0.0
    ):
        raise ValueError(f"loss_increase_tolerance must be finite >= 0.0, got {cfg.loss_increase_tolerance}.")

    incoming_booster = extract_booster(reference_model)
    ref_snapshot = lgb.Booster(model_str=incoming_booster.model_to_string())
    topo = inspect_ensemble_topology(ref_snapshot)
    T = int(topo["num_trees"])
    L = int(topo["total_leaves"])
    topo_fp = compute_booster_topology_fingerprint(ref_snapshot)
    ref_version = compute_model_version(ref_snapshot)
    effective_step = float(cfg.base_eta) / float(T) if cfg.normalize_by_trees else float(cfg.base_eta)

    raw_before = np.asarray(ref_snapshot.predict(X_diag, raw_score=True), dtype=np.float64)
    loss_before = evaluate_weighted_loss_summary(
        raw_before, y_diag, scale_pos_weight=cfg.scale_pos_weight
    )["weighted_loss_mean"]

    def _reject(
        reasons: List[str],
        clip_d: Optional[Dict[str, Any]] = None,
        topo_ok: bool = True,
        nonfinite_preds: int = 0,
        loss_after_val: float = loss_before,
        abs_dz: Optional[np.ndarray] = None,
    ) -> Tuple[Any, CandidateStepResult]:
        cd = clip_d or {
            "max_abs_leaf_delta_cap": cfg.max_abs_leaf_delta_cap,
            "max_unclipped_abs_leaf_delta": 0.0,
            "max_abs_leaf_delta": 0.0,
            "num_clipped_leaves": 0,
            "fraction_clipped_leaves": 0.0,
        }
        dz_stats = (
            {
                "max_abs": float(np.max(abs_dz)),
                "mean_abs": float(np.mean(abs_dz)),
                "median_abs": float(np.median(abs_dz)),
                "p99_abs": float(np.percentile(abs_dz, 99.0)),
            }
            if abs_dz is not None and len(abs_dz) > 0 and np.all(np.isfinite(abs_dz))
            else {"max_abs": float("nan"), "mean_abs": float("nan"), "median_abs": float("nan"), "p99_abs": float("nan")}
            if abs_dz is not None and len(abs_dz) > 0
            else {"max_abs": 0.0, "mean_abs": 0.0, "median_abs": 0.0, "p99_abs": 0.0}
        )
        res = CandidateStepResult(
            accepted=False,
            rejection_reasons=list(reasons),
            model_changed=False,
            reference_model_version=ref_version,
            resulting_model_version=ref_version,
            topology_fingerprint=topo_fp,
            topology_invariant=bool(topo_ok),
            num_trees=T,
            total_leaves=L,
            effective_step_size=float(effective_step),
            l2_reg=float(cfg.l2_reg),
            eval_dataset_role=cfg.eval_dataset_role,
            max_abs_leaf_delta_cap=cd["max_abs_leaf_delta_cap"],
            max_unclipped_abs_leaf_delta=cd["max_unclipped_abs_leaf_delta"],
            max_abs_leaf_delta=cd["max_abs_leaf_delta"],
            num_clipped_leaves=cd["num_clipped_leaves"],
            fraction_clipped_leaves=cd["fraction_clipped_leaves"],
            max_abs_margin_shift=dz_stats["max_abs"],
            mean_abs_margin_shift=dz_stats["mean_abs"],
            median_abs_margin_shift=dz_stats["median_abs"],
            p99_abs_margin_shift=dz_stats["p99_abs"],
            nonfinite_predictions=int(nonfinite_preds),
            weighted_loss_before=float(loss_before),
            weighted_loss_after=float(loss_after_val),
            weighted_loss_delta=float(loss_after_val - loss_before) if np.isfinite(loss_after_val) else float("nan"),
            is_monotonic_descent_guaranteed=False,
            hess_floor=float(cfg.hess_floor),
            dp_enabled=bool(cfg.dp_enabled),
        )
        return ref_snapshot, res

    # Optional strict payload validation before aggregation
    grad_list: List[np.ndarray] = []
    hess_list: List[np.ndarray] = []
    occ_list: List[np.ndarray] = []
    all_have_occ = True

    if cfg.expected_round_id is not None:
        eff_priv_min = bool(cfg.dp_enabled or cfg.privacy_minimal_mode)
        spec = build_expected_payload_spec(
            model_or_booster=ref_snapshot,
            round_id=cfg.expected_round_id,
            scale_pos_weight=cfg.scale_pos_weight,
            allowed_client_ids=cfg.allowed_client_ids,
            expected_dp_enabled=bool(cfg.dp_enabled),
            validation_mode=cfg.validation_mode,
            forbid_occupancy=eff_priv_min,
            privacy_minimal_mode=eff_priv_min,
        )
        batch_ok, batch_errs, valid_payloads = validate_round_payload_batch(
            list(client_stats_or_payloads), spec=spec, require_all_allowed_clients=False
        )
        if not batch_ok:
            return _reject(batch_errs)
        for vp in valid_payloads:
            grad_list.append(vp["grad_sums"])
            hess_list.append(vp["hess_sums"])
            if "occupancy" in vp and vp["occupancy"] is not None:
                occ_list.append(np.asarray(vp["occupancy"]))
            else:
                all_have_occ = False
    else:
        for item in client_stats_or_payloads:
            if isinstance(item, dict):
                grad_list.append(np.asarray(item["grad_sums"], dtype=np.float64))
                hess_list.append(np.asarray(item["hess_sums"], dtype=np.float64))
                if "occupancy" in item and item["occupancy"] is not None:
                    occ_list.append(np.asarray(item["occupancy"]))
                else:
                    all_have_occ = False
            else:
                grad_list.append(item.grad_sums)
                hess_list.append(item.hess_sums)
                occ_list.append(item.occupancy)

    try:
        _, _, raw_delta_v = aggregate_leaf_sufficient_statistics(
            client_grad_sums=grad_list,
            client_hess_sums=hess_list,
            l2_reg=cfg.l2_reg,
            step_size=effective_step,
            validation_mode=cfg.validation_mode,
            client_occupancies=occ_list if (all_have_occ and cfg.validation_mode == "exact" and not cfg.dp_enabled) else None,
            hess_floor=float(cfg.hess_floor),
        )
        delta_v, clip_diag = apply_leaf_delta_trust_region(raw_delta_v, cfg.max_abs_leaf_delta_cap)
    except Exception as exc:
        return _reject([f"Candidate update computation rejected: {exc}"])

    try:
        candidate_booster, _ = apply_leaf_delta_to_booster_copy(ref_snapshot, delta_v=delta_v, topology=topo)
    except Exception as exc:
        return _reject([f"Candidate application/topology check failed: {exc}"], clip_d=clip_diag, topo_ok=False)

    topo_ok, topo_errs = verify_booster_topology_invariance(ref_snapshot, candidate_booster)
    raw_after = np.asarray(candidate_booster.predict(X_diag, raw_score=True), dtype=np.float64)
    nonfinite_preds = int(np.sum(~np.isfinite(raw_after)))
    delta_z = raw_after - raw_before
    abs_dz = np.abs(delta_z)
    loss_after = (
        float("nan")
        if nonfinite_preds > 0
        else evaluate_weighted_loss_summary(
            raw_after, y_diag, scale_pos_weight=cfg.scale_pos_weight
        )["weighted_loss_mean"]
    )

    reasons: List[str] = []
    if not topo_ok:
        reasons.append(f"Topology invariance check failed: {topo_errs}")
    if nonfinite_preds > 0 or not np.isfinite(loss_after):
        reasons.append(f"Non-finite candidate predictions or objective ({nonfinite_preds} non-finite outputs).")
    if np.isfinite(loss_after) and (loss_after > loss_before + float(cfg.loss_increase_tolerance)):
        reasons.append(
            f"Candidate objective worsened ({loss_before:.6f} -> {loss_after:.6f}, "
            f"delta={loss_after - loss_before:+.6f} > tol={cfg.loss_increase_tolerance:.6f})."
        )
    if cfg.max_allowed_abs_margin_shift is not None and np.all(np.isfinite(abs_dz)):
        max_shift = float(np.max(abs_dz))
        if max_shift > float(cfg.max_allowed_abs_margin_shift):
            reasons.append(
                f"Candidate max margin shift {max_shift:.6f} exceeds cap {cfg.max_allowed_abs_margin_shift:.6f}."
            )

    if reasons:
        return _reject(
            reasons,
            clip_d=clip_diag,
            topo_ok=topo_ok,
            nonfinite_preds=nonfinite_preds,
            loss_after_val=loss_after,
            abs_dz=abs_dz,
        )

    cand_version = compute_model_version(candidate_booster)
    res = CandidateStepResult(
        accepted=True,
        rejection_reasons=[],
        model_changed=(cand_version != ref_version),
        reference_model_version=ref_version,
        resulting_model_version=cand_version,
        topology_fingerprint=topo_fp,
        topology_invariant=True,
        num_trees=T,
        total_leaves=L,
        effective_step_size=float(effective_step),
        l2_reg=float(cfg.l2_reg),
        eval_dataset_role=cfg.eval_dataset_role,
        max_abs_leaf_delta_cap=clip_diag["max_abs_leaf_delta_cap"],
        max_unclipped_abs_leaf_delta=clip_diag["max_unclipped_abs_leaf_delta"],
        max_abs_leaf_delta=clip_diag["max_abs_leaf_delta"],
        num_clipped_leaves=clip_diag["num_clipped_leaves"],
        fraction_clipped_leaves=clip_diag["fraction_clipped_leaves"],
        max_abs_margin_shift=float(np.max(abs_dz)),
        mean_abs_margin_shift=float(np.mean(abs_dz)),
        median_abs_margin_shift=float(np.median(abs_dz)),
        p99_abs_margin_shift=float(np.percentile(abs_dz, 99.0)),
        nonfinite_predictions=0,
        weighted_loss_before=float(loss_before),
        weighted_loss_after=float(loss_after),
        weighted_loss_delta=float(loss_after - loss_before),
        is_monotonic_descent_guaranteed=False,
        hess_floor=float(cfg.hess_floor),
        dp_enabled=bool(cfg.dp_enabled),
    )
    return candidate_booster, res
