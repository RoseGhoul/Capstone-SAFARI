import json
import math
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from app_fl.common.config import (
    FL_DP_ADJACENCY,
    FL_DP_CLIP_NORM,
    FL_DP_DELTA,
    FL_DP_HESSIAN_CLIP_NORM,
    FL_DP_MAX_EPSILON,
    FL_DP_MODE,
    FL_DP_NOISE_MULTIPLIER,
)
from app_fl.common.logging import get_fl_logger

logger = get_fl_logger("DPAccountant")

VALID_DP_MODES = ("off", "record_level", "client_level")
VALID_ADJACENCIES = ("add_remove", "replacement")

# Dense grid of Renyi divergence orders alpha > 1 for tight RDP-to-(epsilon, delta) conversion
DEFAULT_RDP_ORDERS: np.ndarray = np.unique(
    np.concatenate(
        [
            np.linspace(1.05, 2.0, 20),
            np.linspace(2.0, 10.0, 33),
            np.linspace(10.0, 64.0, 55),
            np.logspace(np.log10(64.0), np.log10(512.0), 30),
        ]
    )
).astype(np.float64)


class PrivacyBudgetExhaustedError(RuntimeError):
    """
    Raised before executing a federated learning round when the projected cumulative
    privacy expenditure epsilon(delta) would exceed max_epsilon (FL_DP_MAX_EPSILON).
    """


def compute_single_gaussian_rdp(
    orders: np.ndarray,
    noise_multiplier: float,
    sensitivity_scale: float = 1.0,
) -> np.ndarray:
    """
    Computes the Renyi Differential Privacy (RDP) divergence rho(alpha) of order alpha > 1
    for a Gaussian mechanism M(D) = f(D) + N(0, std^2 I), where:
        effective_sigma = noise_multiplier / sensitivity_scale
        rho(alpha) = alpha / (2 * effective_sigma^2) = (alpha * sensitivity_scale^2) / (2 * noise_multiplier^2)
    Reference: Mironov (2017), Proposition 7 ("Renyi Differential Privacy of the Gaussian Mechanism").
    """
    if noise_multiplier <= 0.0:
        raise ValueError(f"noise_multiplier must be strictly positive, got {noise_multiplier}")
    if sensitivity_scale <= 0.0:
        raise ValueError(f"sensitivity_scale must be strictly positive, got {sensitivity_scale}")
    alphas = np.asarray(orders, dtype=np.float64)
    if np.any(alphas <= 1.0):
        raise ValueError("All RDP orders alpha must be strictly greater than 1.0.")
    effective_sigma = float(noise_multiplier) / float(sensitivity_scale)
    return alphas / (2.0 * (effective_sigma ** 2))


def compute_two_release_gaussian_rdp(
    orders: np.ndarray,
    sigma_g: float,
    sigma_h: float,
    sensitivity_scale: float = 1.0,
) -> np.ndarray:
    """
    Computes the composed RDP divergence rho_round(alpha) for the joint release of two
    Gaussian mechanisms in Record-Level DP Leaf Refitting:
      1. Privatized Leaf Gradient Sum vector G_tilde with noise multiplier sigma_g
      2. Privatized Leaf Hessian Sum vector H_tilde with noise multiplier sigma_h
    By sequential composition of RDP (Mironov 2017, Proposition 1):
        rho_round(alpha) = rho_G(alpha) + rho_H(alpha)
                         = (alpha * sensitivity_scale^2) / (2 * sigma_g^2)
                         + (alpha * sensitivity_scale^2) / (2 * sigma_h^2)
    When sigma_g = sigma * sqrt(2) and sigma_h = sigma * sqrt(2), this equals:
        rho_round(alpha) = (alpha * sensitivity_scale^2) / (2 * sigma^2)
    """
    rdp_g = compute_single_gaussian_rdp(orders, sigma_g, sensitivity_scale=sensitivity_scale)
    rdp_h = compute_single_gaussian_rdp(orders, sigma_h, sensitivity_scale=sensitivity_scale)
    return rdp_g + rdp_h


def rdp_to_epsilon(
    orders: np.ndarray,
    rdp: np.ndarray,
    delta: float,
    method: str = "analytical",
) -> Tuple[float, float]:
    """
    Converts an array of RDP values rho(alpha) across orders alpha > 1 to (epsilon, delta)-DP.

    Supports two conversion formulas:
      - "analytical" (default): Balle et al. (2020, Theorem 21) / Canonne, Kamath & Steinke (2020)
        tight analytical bound:
            eps(alpha) = rho(alpha) + (ln(1/delta) + (alpha - 1)*ln(1 - 1/alpha) - ln(alpha)) / (alpha - 1)
      - "classical": Mironov (2017, Proposition 3) standard bound:
            eps(alpha) = rho(alpha) + ln(1/delta) / (alpha - 1)

    Returns (min_epsilon, optimal_alpha).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"Target delta must lie in (0, 1), got {delta}")
    alphas = np.asarray(orders, dtype=np.float64)
    rhos = np.asarray(rdp, dtype=np.float64)
    if alphas.shape != rhos.shape:
        raise ValueError("orders and rdp arrays must have identical shape.")

    if np.all(rhos <= 0.0):
        return 0.0, float(alphas[0])

    log_inv_delta = math.log(1.0 / float(delta))
    if method == "classical":
        eps_candidates = rhos + log_inv_delta / (alphas - 1.0)
    elif method == "analytical":
        # Tight analytical RDP-to-DP conversion (Balle et al., 2020)
        term = (
            log_inv_delta
            + (alphas - 1.0) * np.log(1.0 - 1.0 / alphas)
            - np.log(alphas)
        ) / (alphas - 1.0)
        eps_candidates = np.maximum(0.0, rhos + term)
    else:
        raise ValueError(f"Unknown RDP conversion method: {method}")

    best_idx = int(np.argmin(eps_candidates))
    return float(eps_candidates[best_idx]), float(alphas[best_idx])


class RDPPrivacyAccountant:
    """
    Persistent Renyi Differential Privacy (RDP) Accountant for SAFARI APP Federated Learning.

    Features:
    - Tracks cumulative RDP vector rho_total(alpha) across federated rounds.
    - Supports both "record_level" DP (two-release Gaussian mechanism on leaf G and H)
      and "client_level" DP (single Gaussian mechanism on clipped client leaf-delta vector).
    - Supports both "add_remove" adjacency (primary) and "replacement" adjacency,
      and reports epsilon under both.
    - Enforces hard privacy budget stopping (PrivacyBudgetExhaustedError) BEFORE
      private client data is accessed in a round.
    - Pre-commits round expenditure before client execution so failed, interrupted,
      or gate-rejected rounds can never silently bypass privacy accounting.
    - Persists state atomically to JSON and automatically recovers state on process restart.
    """

    PRIOR_SCOPE_STATEMENT: str = (
        "Conditional on pre-existing fixed baseline prior APP_B_v1 (trained centrally on "
        "historical steps <= 500). This Differential Privacy guarantee protects records "
        "accessed during the federated learning rounds and does NOT retroactively protect "
        "historical centralized records used to train APP_B_v1."
    )

    def __init__(
        self,
        dp_mode: str = FL_DP_MODE,
        adjacency: str = FL_DP_ADJACENCY,
        delta: float = FL_DP_DELTA,
        max_epsilon: float = FL_DP_MAX_EPSILON,
        default_noise_multiplier: float = FL_DP_NOISE_MULTIPLIER,
        default_clip_norm_g: float = FL_DP_CLIP_NORM,
        default_clip_norm_h: float = FL_DP_HESSIAN_CLIP_NORM,
        state_path: Optional[str] = None,
        orders: Optional[np.ndarray] = None,
        prior_model_version: str = "APP_B_v1",
        session_id: Optional[str] = None,
        privacy_reference_version: str = "APP_B_v1",
        resume_session: bool = False,
    ):
        if dp_mode not in VALID_DP_MODES:
            raise ValueError(f"Invalid dp_mode '{dp_mode}'. Must be one of {VALID_DP_MODES}.")
        if adjacency not in VALID_ADJACENCIES:
            raise ValueError(f"Invalid adjacency '{adjacency}'. Must be one of {VALID_ADJACENCIES}.")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if max_epsilon <= 0.0:
            raise ValueError(f"max_epsilon must be > 0, got {max_epsilon}")

        self.dp_mode = dp_mode
        self.adjacency = adjacency
        self.delta = float(delta)
        self.max_epsilon = float(max_epsilon)
        self.default_noise_multiplier = float(default_noise_multiplier)
        self.default_clip_norm_g = float(default_clip_norm_g)
        self.default_clip_norm_h = float(default_clip_norm_h)
        self.state_path = state_path
        self.privacy_reference_version = privacy_reference_version or "APP_B_v1"
        self.prior_model_version = self.privacy_reference_version
        self._explicit_session_id = (session_id is not None)
        self.resume_session = bool(resume_session)
        self.session_id = session_id or f"fl_sess_{uuid.uuid4().hex[:12]}_{int(datetime.now(timezone.utc).timestamp())}"

        self.orders: np.ndarray = (
            np.asarray(orders, dtype=np.float64)
            if orders is not None
            else DEFAULT_RDP_ORDERS.copy()
        )
        self.cumulative_rdp_add_remove: np.ndarray = np.zeros_like(self.orders, dtype=np.float64)
        self.cumulative_rdp_replacement: np.ndarray = np.zeros_like(self.orders, dtype=np.float64)
        self.round_ledger: List[Dict[str, Any]] = []

        # Automatically recover existing state if state_path exists on disk (never reset across restarts)
        if self.state_path and os.path.exists(self.state_path):
            self._load_state_from_disk(self.state_path)

    def _compute_round_rdp_pair(
        self,
        noise_multiplier: float,
        sigma_g: Optional[float] = None,
        sigma_h: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, Optional[float]]:
        """
        Returns (rdp_add_remove, rdp_replacement, resolved_sigma_g, resolved_sigma_h)
        for a single round given the noise calibration.

        Note on sensitivity scaling:
        When noise is calibrated to the active self.adjacency (so under self.adjacency
        the noise-to-sensitivity ratio is sigma_g and sigma_h):
          - If self.adjacency == "add_remove":
              std_G = sigma_g * C_g * sqrt(T)
              Under add_remove: sensitivity = C_g * sqrt(T) -> scale = 1.0
              Under replacement: sensitivity <= 2 * C_g * sqrt(T) -> scale = 2.0
          - If self.adjacency == "replacement":
              std_G = sigma_g * (2 * C_g * sqrt(T))
              Under replacement: sensitivity = 2 * C_g * sqrt(T) -> scale = 1.0
              Under add_remove: sensitivity = C_g * sqrt(T) -> scale = 0.5
        """
        scale_add = 1.0 if self.adjacency == "add_remove" else 0.5
        scale_rep = 2.0 if self.adjacency == "add_remove" else 1.0

        if self.dp_mode == "record_level":
            sg = float(sigma_g) if sigma_g is not None else float(noise_multiplier) * math.sqrt(2.0)
            sh = float(sigma_h) if sigma_h is not None else float(noise_multiplier) * math.sqrt(2.0)
            rdp_add = compute_two_release_gaussian_rdp(self.orders, sg, sh, sensitivity_scale=scale_add)
            rdp_rep = compute_two_release_gaussian_rdp(self.orders, sg, sh, sensitivity_scale=scale_rep)
            return rdp_add, rdp_rep, sg, sh
        elif self.dp_mode == "client_level":
            sg = float(sigma_g) if sigma_g is not None else float(noise_multiplier)
            rdp_add = compute_single_gaussian_rdp(self.orders, sg, sensitivity_scale=scale_add)
            rdp_rep = compute_single_gaussian_rdp(self.orders, sg, sensitivity_scale=scale_rep)
            return rdp_add, rdp_rep, sg, None
        else:
            zeros = np.zeros_like(self.orders, dtype=np.float64)
            return zeros, zeros, 0.0, None

    @property
    def active_cumulative_rdp(self) -> np.ndarray:
        return (
            self.cumulative_rdp_add_remove
            if self.adjacency == "add_remove"
            else self.cumulative_rdp_replacement
        )

    @property
    def active_session_id(self) -> Optional[str]:
        """Returns the active session identifier."""
        return getattr(self, "session_id", None)

    @property
    def cumulative_epsilon(self) -> float:
        """Returns current cumulative epsilon at target delta (convenience property)."""
        return self.get_epsilon()

    def get_epsilon(self, delta: Optional[float] = None, method: str = "analytical") -> float:
        """Returns current cumulative epsilon at target delta for the configured adjacency model."""
        if self.dp_mode == "off" or len(self.round_ledger) == 0:
            return 0.0
        target_delta = float(delta) if delta is not None else self.delta
        eps, _ = rdp_to_epsilon(self.orders, self.active_cumulative_rdp, target_delta, method=method)
        return eps

    def get_detailed_accounting(self, delta: Optional[float] = None) -> Dict[str, Any]:
        """Returns complete current privacy accounting state across both conversion methods and adjacencies."""
        target_delta = float(delta) if delta is not None else self.delta
        if self.dp_mode == "off":
            return {
                "dp_enabled": False,
                "dp_mode": "off",
                "adjacency_model": "none",
                "rounds_accounted": 0,
                "cumulative_epsilon": 0.0,
                "delta": target_delta,
                "max_epsilon_budget": self.max_epsilon,
            }

        eps_active, opt_alpha = rdp_to_epsilon(
            self.orders, self.active_cumulative_rdp, target_delta, method="analytical"
        )
        eps_classical, _ = rdp_to_epsilon(
            self.orders, self.active_cumulative_rdp, target_delta, method="classical"
        )
        eps_add_remove, _ = rdp_to_epsilon(
            self.orders, self.cumulative_rdp_add_remove, target_delta, method="analytical"
        )
        eps_replacement, _ = rdp_to_epsilon(
            self.orders, self.cumulative_rdp_replacement, target_delta, method="analytical"
        )
        last_entry = self.round_ledger[-1] if self.round_ledger else {}
        return {
            "dp_enabled": True,
            "dp_mode": self.dp_mode,
            "adjacency_model": f"{self.dp_mode}_{self.adjacency}",
            "adjacency_type": self.adjacency,
            "session_id": getattr(self, "session_id", None),
            "round_id": last_entry.get("round_id"),
            "privacy_reference_version": getattr(self, "privacy_reference_version", "APP_B_v1"),
            "prior_model_version": getattr(self, "privacy_reference_version", self.prior_model_version),
            "prior_privacy_scope": self.PRIOR_SCOPE_STATEMENT,
            "rounds_accounted": len(self.round_ledger),
            "noise_multiplier": float(last_entry.get("noise_multiplier", self.default_noise_multiplier)),
            "sigma_g": last_entry.get("sigma_g"),
            "sigma_h": last_entry.get("sigma_h"),
            "clip_norm_g": float(last_entry.get("clip_norm_g", self.default_clip_norm_g)),
            "clip_norm_h": last_entry.get("clip_norm_h", self.default_clip_norm_h if self.dp_mode == "record_level" else None),
            "delta_2_g": last_entry.get("delta_2_g"),
            "delta_2_h": last_entry.get("delta_2_h"),
            "round_epsilon": float(last_entry.get("round_epsilon", 0.0)),
            "cumulative_epsilon": round(float(eps_active), 6),
            "cumulative_epsilon_classical_mironov": round(float(eps_classical), 6),
            "cumulative_epsilon_add_remove": round(float(eps_add_remove), 6),
            "cumulative_epsilon_replacement": round(float(eps_replacement), 6),
            "optimal_rdp_order_alpha": round(float(opt_alpha), 4),
            "delta": target_delta,
            "max_epsilon": self.max_epsilon,
            "max_epsilon_budget": self.max_epsilon,
            "remaining_epsilon_budget": round(max(0.0, self.max_epsilon - eps_active), 6),
            "budget_exhausted": bool(eps_active > self.max_epsilon),
        }


    def project_next_round_epsilon(
        self,
        noise_multiplier: Optional[float] = None,
        sigma_g: Optional[float] = None,
        sigma_h: Optional[float] = None,
        delta: Optional[float] = None,
    ) -> Tuple[float, float]:
        """
        Computes (projected_cumulative_epsilon, standalone_round_epsilon) if one additional
        round with the given noise multiplier were executed.
        """
        if self.dp_mode == "off":
            return 0.0, 0.0
        nm = float(noise_multiplier) if noise_multiplier is not None else self.default_noise_multiplier
        target_delta = float(delta) if delta is not None else self.delta
        rdp_add, rdp_rep, _, _ = self._compute_round_rdp_pair(nm, sigma_g=sigma_g, sigma_h=sigma_h)
        round_rdp = rdp_add if self.adjacency == "add_remove" else rdp_rep
        next_total_rdp = self.active_cumulative_rdp + round_rdp

        proj_eps, _ = rdp_to_epsilon(self.orders, next_total_rdp, target_delta, method="analytical")
        round_eps, _ = rdp_to_epsilon(self.orders, round_rdp, target_delta, method="analytical")
        return float(proj_eps), float(round_eps)

    def can_afford_round(
        self,
        noise_multiplier: Optional[float] = None,
        sigma_g: Optional[float] = None,
        sigma_h: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """
        Checks whether executing one additional round stays within self.max_epsilon.
        Returns (allowed, projected_cumulative_epsilon).
        """
        if self.dp_mode == "off":
            return True, 0.0
        proj_eps, _ = self.project_next_round_epsilon(
            noise_multiplier=noise_multiplier,
            sigma_g=sigma_g,
            sigma_h=sigma_h,
        )
        return bool(proj_eps <= self.max_epsilon), proj_eps

    def precommit_round(
        self,
        server_round: int,
        num_trees: int,
        noise_multiplier: Optional[float] = None,
        sigma_g: Optional[float] = None,
        sigma_h: Optional[float] = None,
        clip_norm_g: Optional[float] = None,
        clip_norm_h: Optional[float] = None,
        participating_clients: int = 3,
        session_id: Optional[str] = None,
        round_id: Optional[str] = None,
        parent_model_version: Optional[str] = None,
        privacy_reference_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Verifies budget availability and IMMEDIATELY commits the round's privacy expenditure
        before private client data is accessed.
        If projected epsilon > max_epsilon, raises PrivacyBudgetExhaustedError before
        modifying state or accessing private data.
        Persists state to disk immediately so interrupted/failed rounds cannot bypass accounting.
        """
        sess_id = session_id or self.session_id
        self.session_id = sess_id
        r_id = round_id or f"{sess_id}_r{int(server_round)}"

        # Enforce unique round ID across entire ledger history
        if any(e.get("round_id") == r_id for e in self.round_ledger if isinstance(e, dict)):
            raise ValueError(
                f"Round ID '{r_id}' has already been pre-committed in this accountant ledger. "
                "Duplicate round IDs are strictly rejected."
            )

        if self.dp_mode == "off":
            entry_off = {
                "ledger_entry_index": len(self.round_ledger) + 1,
                "session_id": sess_id,
                "server_round": int(server_round),
                "round_id": r_id,
                "dp_enabled": False,
                "dp_mode": "off",
                "round_epsilon": 0.0,
                "cumulative_epsilon": 0.0,
                "status": "completed",
            }
            return entry_off

        if noise_multiplier is not None and (
            isinstance(noise_multiplier, bool)
            or not isinstance(noise_multiplier, (int, float))
            or not math.isfinite(float(noise_multiplier))
            or float(noise_multiplier) <= 0.0
        ):
            raise ValueError(f"Invalid noise_multiplier '{noise_multiplier}': must be positive finite float.")
        if clip_norm_g is not None and (
            isinstance(clip_norm_g, bool)
            or not isinstance(clip_norm_g, (int, float))
            or not math.isfinite(float(clip_norm_g))
            or float(clip_norm_g) <= 0.0
        ):
            raise ValueError(f"Invalid clip_norm_g '{clip_norm_g}': must be positive finite float.")
        if clip_norm_h is not None and (
            isinstance(clip_norm_h, bool)
            or not isinstance(clip_norm_h, (int, float))
            or not math.isfinite(float(clip_norm_h))
            or float(clip_norm_h) <= 0.0
        ):
            raise ValueError(f"Invalid clip_norm_h '{clip_norm_h}': must be positive finite float.")

        nm = float(noise_multiplier) if noise_multiplier is not None else self.default_noise_multiplier
        cg = float(clip_norm_g) if clip_norm_g is not None else self.default_clip_norm_g
        ch = float(clip_norm_h) if clip_norm_h is not None else self.default_clip_norm_h
        n_trees = max(1, int(num_trees))

        allowed, proj_eps = self.can_afford_round(
            noise_multiplier=nm,
            sigma_g=sigma_g,
            sigma_h=sigma_h,
        )
        if not allowed:
            current_eps = self.get_epsilon()
            raise PrivacyBudgetExhaustedError(
                f"Differential Privacy budget exhausted before round {server_round}: "
                f"current epsilon={current_eps:.4f}, projected epsilon={proj_eps:.4f} "
                f"> max_epsilon={self.max_epsilon:.4f} (delta={self.delta:.2e}, "
                f"dp_mode={self.dp_mode}, adjacency={self.adjacency}, sigma={nm})."
            )

        rdp_add, rdp_rep, resolved_sg, resolved_sh = self._compute_round_rdp_pair(
            nm, sigma_g=sigma_g, sigma_h=sigma_h
        )
        round_rdp_active = rdp_add if self.adjacency == "add_remove" else rdp_rep
        round_eps, _ = rdp_to_epsilon(self.orders, round_rdp_active, self.delta, method="analytical")

        # Update cumulative RDP vectors
        self.cumulative_rdp_add_remove = self.cumulative_rdp_add_remove + rdp_add
        self.cumulative_rdp_replacement = self.cumulative_rdp_replacement + rdp_rep

        cum_eps_active, opt_alpha = rdp_to_epsilon(
            self.orders, self.active_cumulative_rdp, self.delta, method="analytical"
        )
        cum_eps_classical, _ = rdp_to_epsilon(
            self.orders, self.active_cumulative_rdp, self.delta, method="classical"
        )
        cum_eps_add, _ = rdp_to_epsilon(
            self.orders, self.cumulative_rdp_add_remove, self.delta, method="analytical"
        )
        cum_eps_rep, _ = rdp_to_epsilon(
            self.orders, self.cumulative_rdp_replacement, self.delta, method="analytical"
        )

        sens_factor = 1.0 if self.adjacency == "add_remove" else 2.0
        if self.dp_mode == "record_level":
            delta_2_g = round(sens_factor * cg * math.sqrt(n_trees), 6)
            delta_2_h = round(sens_factor * ch * math.sqrt(n_trees), 6)
        else:
            delta_2_g = round(sens_factor * cg, 6)
            delta_2_h = None

        entry = {
            "ledger_entry_index": len(self.round_ledger) + 1,
            "session_id": sess_id,
            "server_round": int(server_round),
            "round_id": r_id,
            "status": "dispatched_private_data_accessed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dp_enabled": True,
            "dp_mode": self.dp_mode,
            "adjacency_model": f"{self.dp_mode}_{self.adjacency}",
            "adjacency_type": self.adjacency,
            "parent_model_version": parent_model_version or self.prior_model_version,
            "privacy_reference_version": privacy_reference_version or self.privacy_reference_version,
            "prior_model_version": getattr(self, "privacy_reference_version", self.prior_model_version),
            "participating_clients": int(participating_clients),
            "num_shared_trees": n_trees,
            "noise_multiplier": nm,
            "sigma_g": round(float(resolved_sg), 6),
            "sigma_h": round(float(resolved_sh), 6) if resolved_sh is not None else None,
            "clip_norm_g": cg,
            "clip_norm_h": ch if self.dp_mode == "record_level" else None,
            "delta_2_g": delta_2_g,
            "delta_2_h": delta_2_h,
            "delta": self.delta,
            "round_epsilon": round(float(round_eps), 6),
            "cumulative_epsilon": round(float(cum_eps_active), 6),
            "cumulative_epsilon_classical_mironov": round(float(cum_eps_classical), 6),
            "cumulative_epsilon_add_remove": round(float(cum_eps_add), 6),
            "cumulative_epsilon_replacement": round(float(cum_eps_rep), 6),
            "optimal_rdp_order_alpha": round(float(opt_alpha), 4),
            "max_epsilon": self.max_epsilon,
            "max_epsilon_budget": self.max_epsilon,
            "candidate_version": None,
            "accepted": None,
        }
        self.round_ledger.append(entry)

        if self.state_path:
            self.save(self.state_path)

        return dict(entry)

    def finalize_round(
        self,
        server_round: int,
        candidate_version: Optional[str] = None,
        accepted: Optional[bool] = None,
        status: str = "completed",
        session_id: Optional[str] = None,
        round_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Updates the most recent pre-committed ledger entry for server_round with
        post-aggregation outcome metadata without altering or double-counting RDP expenditure.
        """
        if self.dp_mode == "off":
            return {
                "dp_enabled": False,
                "dp_mode": "off",
                "server_round": int(server_round),
                "round_epsilon": 0.0,
                "cumulative_epsilon": 0.0,
            }

        # Check for duplicate candidate_version across existing finalized rounds
        if candidate_version is not None:
            if any(
                isinstance(e, dict) and e.get("candidate_version") == candidate_version
                for e in self.round_ledger
            ):
                raise ValueError(
                    f"Candidate version '{candidate_version}' has already been finalized in this accountant ledger. "
                    "Duplicate candidate version associations are strictly rejected."
                )

        target_entry = None
        if round_id is not None:
            for entry in reversed(self.round_ledger):
                if (
                    isinstance(entry, dict)
                    and entry.get("round_id") == round_id
                    and entry.get("status") == "dispatched_private_data_accessed"
                ):
                    target_entry = entry
                    break
        elif session_id is not None:
            for entry in reversed(self.round_ledger):
                if (
                    isinstance(entry, dict)
                    and entry.get("session_id") == session_id
                    and entry.get("server_round") == int(server_round)
                    and entry.get("status") == "dispatched_private_data_accessed"
                ):
                    target_entry = entry
                    break
        else:
            for entry in reversed(self.round_ledger):
                if (
                    isinstance(entry, dict)
                    and entry.get("server_round") == int(server_round)
                    and entry.get("status") == "dispatched_private_data_accessed"
                ):
                    target_entry = entry
                    break

        if target_entry is None:
            raise RuntimeError(
                f"Cannot finalize round {server_round} (round_id={round_id}): "
                "round was not pre-committed or has already been finalized."
            )

        target_entry["status"] = status
        target_entry["candidate_version"] = candidate_version
        target_entry["accepted"] = accepted
        target_entry["finalized_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        if session_id is not None:
            self.session_id = session_id
        elif target_entry.get("session_id") is not None:
            self.session_id = target_entry.get("session_id")

        if self.state_path:
            self.save(self.state_path)

        return dict(target_entry)

    def record_round(
        self,
        server_round: int,
        num_trees: int = 4,
        noise_multiplier: Optional[float] = None,
        sigma_g: Optional[float] = None,
        sigma_h: Optional[float] = None,
        clip_norm_g: Optional[float] = None,
        clip_norm_h: Optional[float] = None,
        participating_clients: int = 3,
        candidate_version: Optional[str] = None,
        accepted: Optional[bool] = None,
        session_id: Optional[str] = None,
        round_id: Optional[str] = None,
        parent_model_version: Optional[str] = None,
        privacy_reference_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Convenience method that pre-commits and finalizes a round in a single call.
        """
        entry = self.precommit_round(
            server_round=server_round,
            num_trees=num_trees,
            noise_multiplier=noise_multiplier,
            sigma_g=sigma_g,
            sigma_h=sigma_h,
            clip_norm_g=clip_norm_g,
            clip_norm_h=clip_norm_h,
            participating_clients=participating_clients,
            session_id=session_id,
            round_id=round_id,
            parent_model_version=parent_model_version,
            privacy_reference_version=privacy_reference_version,
        )
        return self.finalize_round(
            server_round=server_round,
            candidate_version=candidate_version,
            accepted=accepted,
            status="completed",
            session_id=session_id or entry.get("session_id"),
            round_id=round_id or entry.get("round_id"),
        )

    def save(self, path: Optional[str] = None) -> str:
        """Atomically persists the complete accountant state and ledger to JSON."""
        target = path or self.state_path
        if not target:
            raise ValueError("No state_path specified for RDPPrivacyAccountant.save().")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        temp_path = f"{target}.tmp_{uuid.uuid4().hex[:8]}"
        payload = {
            "schema_version": "1.0",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dp_mode": self.dp_mode,
            "adjacency": self.adjacency,
            "delta": self.delta,
            "max_epsilon": self.max_epsilon,
            "default_noise_multiplier": self.default_noise_multiplier,
            "default_clip_norm_g": self.default_clip_norm_g,
            "default_clip_norm_h": self.default_clip_norm_h,
            "active_session_id": getattr(self, "session_id", None),
            "privacy_reference_version": getattr(self, "privacy_reference_version", "APP_B_v1"),
            "prior_model_version": getattr(self, "privacy_reference_version", self.prior_model_version),
            "prior_privacy_scope": self.PRIOR_SCOPE_STATEMENT,
            "summary": self.get_detailed_accounting(),
            "orders": self.orders.tolist(),
            "cumulative_rdp_add_remove": self.cumulative_rdp_add_remove.tolist(),
            "cumulative_rdp_replacement": self.cumulative_rdp_replacement.tolist(),
            "round_ledger": self.round_ledger,
        }
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(temp_path, target)
        except Exception:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            raise
        return target

    def _load_state_from_disk(self, path: str) -> None:
        """Loads persisted accountant state from disk, preventing session-restart resets."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        saved_mode = data.get("dp_mode", self.dp_mode)
        saved_adj = data.get("adjacency", self.adjacency)
        if saved_mode != self.dp_mode:
            raise ValueError(
                f"Persisted accountant state at {path} has dp_mode='{saved_mode}', "
                f"which conflicts with requested dp_mode='{self.dp_mode}'. "
                "Cannot conflate different DP modes in the same accountant ledger."
            )
        if saved_adj != self.adjacency:
            raise ValueError(
                f"Persisted accountant state at {path} has adjacency='{saved_adj}', "
                f"which conflicts with requested adjacency='{self.adjacency}'."
            )

        if "orders" in data and data["orders"] is not None:
            orders_raw = data["orders"]
            if not isinstance(orders_raw, (list, tuple, np.ndarray)) or len(orders_raw) == 0:
                raise ValueError(f"Persisted orders in {path} must be a non-empty list of orders.")
            if any(isinstance(x, bool) for x in orders_raw):
                raise ValueError(f"Persisted orders in {path} contains invalid boolean value(s).")
            try:
                parsed_orders = np.asarray(orders_raw, dtype=np.float64)
            except Exception as exc:
                raise ValueError(f"Persisted orders in {path} cannot be parsed as floats: {exc}") from exc
            if (
                parsed_orders.ndim != 1
                or len(parsed_orders) == 0
                or not np.all(np.isfinite(parsed_orders))
                or np.any(parsed_orders <= 1.0)
            ):
                raise ValueError(
                    f"Persisted orders array in {path} contains invalid, empty, non-finite, or orders <= 1.0."
                )
            self.orders = parsed_orders
        elif self.orders is not None and len(self.orders) > 0:
            pass
        else:
            self.orders = DEFAULT_RDP_ORDERS.copy()

        top_delta = data.get("delta")
        if top_delta is not None and (
            isinstance(top_delta, bool)
            or not isinstance(top_delta, (int, float))
            or not math.isfinite(float(top_delta))
            or not (0.0 < float(top_delta) < 1.0)
        ):
            raise ValueError(f"Persisted accountant state at {path} has invalid delta ({top_delta}).")

        top_max_eps = data.get("max_epsilon", data.get("max_epsilon_budget"))
        if top_max_eps is not None and (
            isinstance(top_max_eps, bool)
            or not isinstance(top_max_eps, (int, float))
            or not math.isfinite(float(top_max_eps))
            or float(top_max_eps) <= 0.0
        ):
            raise ValueError(f"Persisted accountant state at {path} has invalid max_epsilon ({top_max_eps}).")

        raw_ledger = data.get("round_ledger")
        if raw_ledger is not None and not isinstance(raw_ledger, list):
            raise ValueError(f"Persisted round_ledger in {path} must be a list, got {type(raw_ledger).__name__}.")
        self.round_ledger = list(raw_ledger) if raw_ledger is not None else []

        # Reconstruct cumulative RDP from round ledger in memory across all entries that accessed private data
        reconstructed_add = np.zeros_like(self.orders, dtype=np.float64)
        reconstructed_rep = np.zeros_like(self.orders, dtype=np.float64)
        for idx, e in enumerate(self.round_ledger):
            if not isinstance(e, dict):
                raise ValueError(
                    f"Malformed round ledger entry at index {idx} in {path}: expected dict, got {type(e).__name__}."
                )
            st = e.get("status")
            if st not in ("completed", "dispatched_private_data_accessed", "Started_Precommitted", "aborted_no_private_data", "off"):
                raise ValueError(
                    f"Corrupted or unsupported round status '{st}' in accountant round ledger at index {idx} in {path}."
                )
            if st in ("completed", "dispatched_private_data_accessed", "Started_Precommitted"):
                nm = e.get("noise_multiplier")
                if nm is None or isinstance(nm, bool) or not (isinstance(nm, (int, float)) and math.isfinite(nm) and nm > 0):
                    raise ValueError(
                        f"Ledger entry at index {idx} (round {e.get('server_round', idx)}) in {path} "
                        f"is missing a valid positive finite noise_multiplier (got {nm}). Cannot reconstruct privacy state."
                    )
                sg = e.get("sigma_g")
                sh = e.get("sigma_h")
                if sg is not None and (isinstance(sg, bool) or not (isinstance(sg, (int, float)) and math.isfinite(sg) and sg > 0)):
                    raise ValueError(
                        f"Ledger entry at index {idx} in {path} has invalid non-finite or non-positive sigma_g ({sg})."
                    )
                if sh is not None and (isinstance(sh, bool) or not (isinstance(sh, (int, float)) and math.isfinite(sh) and sh > 0)):
                    raise ValueError(
                        f"Ledger entry at index {idx} in {path} has invalid non-finite or non-positive sigma_h ({sh})."
                    )
                e_delta = e.get("delta")
                if e_delta is not None and (
                    isinstance(e_delta, bool)
                    or not isinstance(e_delta, (int, float))
                    or not math.isfinite(float(e_delta))
                    or not (0.0 < float(e_delta) < 1.0)
                ):
                    raise ValueError(
                        f"Ledger entry at index {idx} in {path} has invalid delta ({e_delta})."
                    )
                e_max_eps = e.get("max_epsilon", e.get("max_epsilon_budget"))
                if e_max_eps is not None and (
                    isinstance(e_max_eps, bool)
                    or not isinstance(e_max_eps, (int, float))
                    or not math.isfinite(float(e_max_eps))
                    or float(e_max_eps) <= 0.0
                ):
                    raise ValueError(
                        f"Ledger entry at index {idx} in {path} has invalid max_epsilon ({e_max_eps})."
                    )
                rdp_add, rdp_rep, _, _ = self._compute_round_rdp_pair(
                    float(nm),
                    sigma_g=float(sg) if sg is not None else None,
                    sigma_h=float(sh) if sh is not None else None,
                )
                reconstructed_add += rdp_add
                reconstructed_rep += rdp_rep

        if "cumulative_rdp_add_remove" in data and data["cumulative_rdp_add_remove"] is not None:
            stored_add_raw = data["cumulative_rdp_add_remove"]
            if not isinstance(stored_add_raw, (list, tuple, np.ndarray)) or any(isinstance(x, bool) for x in stored_add_raw):
                raise ValueError(f"Persisted cumulative_rdp_add_remove in {path} contains invalid boolean or non-list data.")
            stored_add = np.asarray(stored_add_raw, dtype=np.float64)
            if not np.all(np.isfinite(stored_add)):
                raise ValueError(f"Persisted cumulative_rdp_add_remove in {path} contains non-finite values.")
            if stored_add.shape != reconstructed_add.shape or not np.allclose(stored_add, reconstructed_add, atol=1e-4, rtol=1e-4):
                raise ValueError(
                    f"Persisted cumulative_rdp_add_remove at {path} contradicts round ledger recomputed RDP."
                )
            self.cumulative_rdp_add_remove = stored_add
        else:
            self.cumulative_rdp_add_remove = reconstructed_add

        if "cumulative_rdp_replacement" in data and data["cumulative_rdp_replacement"] is not None:
            stored_rep_raw = data["cumulative_rdp_replacement"]
            if not isinstance(stored_rep_raw, (list, tuple, np.ndarray)) or any(isinstance(x, bool) for x in stored_rep_raw):
                raise ValueError(f"Persisted cumulative_rdp_replacement in {path} contains invalid boolean or non-list data.")
            stored_rep = np.asarray(stored_rep_raw, dtype=np.float64)
            if not np.all(np.isfinite(stored_rep)):
                raise ValueError(f"Persisted cumulative_rdp_replacement in {path} contains non-finite values.")
            if stored_rep.shape != reconstructed_rep.shape or not np.allclose(stored_rep, reconstructed_rep, atol=1e-4, rtol=1e-4):
                raise ValueError(
                    f"Persisted cumulative_rdp_replacement at {path} contradicts round ledger recomputed RDP."
                )
            self.cumulative_rdp_replacement = stored_rep
        else:
            self.cumulative_rdp_replacement = reconstructed_rep

        # Session identity handling (Fix F-08.1):
        if self._explicit_session_id:
            # Caller explicitly passed session_id; preserve it and never overwrite
            pass
        elif self.resume_session:
            # Explicit resumption requested; inherit persisted active_session_id if present
            self.session_id = data.get("active_session_id", self.session_id)
        else:
            # Fresh session without explicit ID: preserve newly generated unique session_id!
            pass

        self.privacy_reference_version = data.get("privacy_reference_version", "APP_B_v1")
        self.prior_model_version = self.privacy_reference_version
        logger.info(
            f"Recovered RDPPrivacyAccountant state from {path}: "
            f"{len(self.round_ledger)} round(s), cumulative_epsilon={self.get_epsilon():.4f}"
        )
