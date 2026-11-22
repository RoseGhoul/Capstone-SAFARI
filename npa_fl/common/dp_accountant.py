from __future__ import annotations

"""
NPA Phase C2.4 Differential Privacy Accountant (Mechanism A: Pre-Noise Clipped Leaf Stats).

Implements the frozen C2.4A-R2 / C2.4B-0 Rényi Differential Privacy (RDP) specification:
- 257-point dense order grid DENSE_RDP_ORDERS over [1.01, 512.0].
- Balle et al. (2020) Proposition 3 RDP-to-(epsilon, delta)-DP conversion.
- IEEE-754-safe effective noise calibration via Brent root-finding + iterative
  math.nextafter upward tightening over exact runtime attempt summation.
- Physical noise scales (sigma_grad, sigma_hess) for Mechanism A under T-tree leaf
  sensitivity bounds:
    - add_remove:        Delta_G = sqrt(T) * C_g,    Delta_H = sqrt(T) * C_h
    - intra_replacement: Delta_G = 2 * sqrt(T) * C_g, Delta_H = sqrt(2 * T) * C_h
- Dual-relation accounting tracking both add_remove and intra_replacement RDP scalars
  simultaneously from the physical (sigma_grad, sigma_hess) scales.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import brentq as _scipy_brentq
except ImportError:  # pragma: no cover - fallback only if scipy is unavailable
    _scipy_brentq = None

from .config import (
    DEFAULT_DP_ACCOUNTANT,
    DEFAULT_DP_CLIP_GRAD,
    DEFAULT_DP_CLIP_HESS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_GRAD_RDP_SHARE,
    DEFAULT_DP_MAX_CALIBRATION_ROUND_STEPS,
    DEFAULT_DP_MECHANISM,
    DEFAULT_DP_PRIVACY_ADJACENCY,
    DEFAULT_DP_RNG_MODE,
    VALID_DP_PRIVACY_ADJACENCIES,
    VALID_DP_RNG_MODES,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)

# Frozen 257-point dense RDP order grid spanning [1.01, 512.0]
DENSE_RDP_ORDERS: np.ndarray = np.asarray(
    [1.0 + x / 100.0 for x in range(1, 100)]   # 1.01 .. 1.99 step 0.01 (99 pts)
    + [2.0 + x / 10.0 for x in range(0, 100)]  # 2.0  .. 11.9 step 0.1  (100 pts)
    + [12.0 + x for x in range(0, 53)]         # 12.0 .. 64.0 step 1.0  (53 pts)
    + [80.0, 100.0, 128.0, 256.0, 512.0],      # high-order tail       (5 pts)
    dtype=np.float64,
)


def _bisect_monotone_root(func, a: float, b: float, xtol: float = 1e-12, max_iter: int = 200) -> float:
    fa = float(func(a))
    fb = float(func(b))
    if fa * fb > 0.0:
        raise ValueError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}.")
    lo, hi = float(a), float(b)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if abs(hi - lo) <= xtol or mid == lo or mid == hi:
            return mid
        fmid = float(func(mid))
        if fmid == 0.0:
            return mid
        if (fa > 0.0 and fmid > 0.0) or (fa < 0.0 and fmid < 0.0):
            lo, fa = mid, fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_mechanism_a_sensitivities(
    num_trees: int,
    clip_grad: float = DEFAULT_DP_CLIP_GRAD,
    clip_hess: float = DEFAULT_DP_CLIP_HESS,
    adjacency: str = DEFAULT_DP_PRIVACY_ADJACENCY,
) -> Tuple[float, float]:
    """
    Computes frozen Mechanism A L2 sensitivities (Delta_G_2, Delta_H_2) across T trees.

    Because each applicant maps to at most one leaf per tree across T trees:
      - add_remove:
          Delta_G_2 = sqrt(T) * C_g
          Delta_H_2 = sqrt(T) * C_h
      - intra_replacement (conservative symmetric gradient bound, tight nonnegative Hessian):
          Delta_G_2 = 2 * sqrt(T) * C_g
          Delta_H_2 = sqrt(2 * T) * C_h
    """
    t_int = int(num_trees)
    if t_int <= 0:
        raise ValueError(f"num_trees must be a positive integer, got {num_trees!r}.")
    c_g = float(clip_grad)
    c_h = float(clip_hess)
    if not math.isfinite(c_g) or c_g <= 0.0:
        raise ValueError(f"clip_grad must be finite and > 0, got {clip_grad!r}.")
    if not math.isfinite(c_h) or c_h <= 0.0:
        raise ValueError(f"clip_hess must be finite and > 0, got {clip_hess!r}.")

    adj = normalize_dp_privacy_adjacency(adjacency)

    sqrt_t = math.sqrt(float(t_int))
    if adj == "add_remove":
        return float(sqrt_t * c_g), float(sqrt_t * c_h)
    # adj == "replacement" (normalizes historical "intra_replacement")
    return float(2.0 * sqrt_t * c_g), float(math.sqrt(2.0 * float(t_int)) * c_h)


def rdp_to_dp(
    s_scalar_or_curve: float | np.ndarray,
    orders: Iterable[float] = DENSE_RDP_ORDERS,
    delta: float = DEFAULT_DP_DELTA,
) -> Tuple[float, float]:
    """
    Converts RDP into (epsilon, delta)-DP using Balle et al. (2020) Proposition 3.

    Accepts either:
      - a scalar RDP accumulator S >= 0 where eps_RDP(alpha) = alpha * S, OR
      - a 1D array of RDP values evaluated at `orders`.

    Returns:
        (best_epsilon, optimal_order)
    """
    delta_f = float(delta)
    if not math.isfinite(delta_f) or not (0.0 < delta_f < 1.0):
        raise ValueError(f"delta must lie strictly in (0, 1), got {delta!r}.")

    orders_arr = np.asarray(list(orders) if not isinstance(orders, np.ndarray) else orders, dtype=np.float64)
    if orders_arr.ndim != 1 or orders_arr.size == 0:
        raise ValueError("orders must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(orders_arr)) or np.any(orders_arr <= 1.0):
        raise ValueError("All RDP orders alpha must be finite and strictly > 1.0.")

    if np.ndim(s_scalar_or_curve) == 0:
        s_val = float(s_scalar_or_curve)
        if not math.isfinite(s_val) or s_val < 0.0:
            raise ValueError(f"RDP scalar S must be finite and >= 0, got {s_scalar_or_curve!r}.")
        if s_val == 0.0:
            return 0.0, float(orders_arr[-1])
        rdp_arr = orders_arr * s_val
    else:
        rdp_arr = np.asarray(s_scalar_or_curve, dtype=np.float64)
        if rdp_arr.shape != orders_arr.shape:
            raise ValueError(f"rdp curve shape {rdp_arr.shape} must match orders shape {orders_arr.shape}.")
        if not np.all(np.isfinite(rdp_arr)) or np.any(rdp_arr < 0.0):
            raise ValueError("All RDP curve values must be finite and >= 0.")

    log_delta = math.log(delta_f)
    candidates = rdp_arr + np.log((orders_arr - 1.0) / orders_arr) - (log_delta + np.log(orders_arr)) / (orders_arr - 1.0)
    best_idx = int(np.argmin(candidates))
    best_eps = max(0.0, float(candidates[best_idx]))
    return best_eps, float(orders_arr[best_idx])


def _runtime_accumulated_s(
    m_eff: float,
    max_attempts: int,
    grad_rdp_share: float,
    hess_rdp_share: float,
) -> float:
    """Sequential IEEE-754 summation matching runtime per-attempt charging."""
    m_g = float(m_eff) / math.sqrt(float(grad_rdp_share))
    m_h = float(m_eff) / math.sqrt(float(hess_rdp_share))
    rho_attempt = (0.5 / (m_g * m_g)) + (0.5 / (m_h * m_h))
    s_total = 0.0
    for _ in range(int(max_attempts)):
        s_total += rho_attempt
    return s_total


def derive_component_noise_scales(
    m_eff: float,
    delta_g_2: float,
    delta_h_2: float,
    grad_rdp_share: float = DEFAULT_DP_GRAD_RDP_SHARE,
) -> Tuple[float, float, float, float]:
    """
    Derives (sigma_grad, sigma_hess, m_grad, m_hess) from effective noise multiplier `m_eff`
    and L2 sensitivities (delta_g_2, delta_h_2):
      m_G = m_eff / sqrt(w_G),   sigma_G = m_G * delta_G_2
      m_H = m_eff / sqrt(w_H),   sigma_H = m_H * delta_H_2
    """
    m_f = float(m_eff)
    dg = float(delta_g_2)
    dh = float(delta_h_2)
    wg = float(grad_rdp_share)
    if not math.isfinite(m_f) or m_f <= 0.0:
        raise ValueError(f"m_eff must be finite and > 0, got {m_eff!r}.")
    if not math.isfinite(dg) or dg <= 0.0 or not math.isfinite(dh) or dh <= 0.0:
        raise ValueError(f"Sensitivities must be finite and > 0, got ({delta_g_2!r}, {delta_h_2!r}).")
    if not math.isfinite(wg) or not (0.0 < wg < 1.0):
        raise ValueError(f"grad_rdp_share must lie strictly in (0, 1), got {grad_rdp_share!r}.")

    wh = 1.0 - wg
    m_g = m_f / math.sqrt(wg)
    m_h = m_f / math.sqrt(wh)
    sigma_g = m_g * dg
    sigma_h = m_h * dh
    return float(sigma_g), float(sigma_h), float(m_g), float(m_h)


def compute_attempt_rdp_weights(
    num_trees: int,
    clip_grad: float,
    clip_hess: float,
    sigma_grad: float,
    sigma_hess: float,
) -> Dict[str, float]:
    """
    Computes exact physical per-attempt Gaussian RDP scalar weights (S_attempt) for both
    `add_remove` and `intra_replacement` relations given the actual noise scales
    (sigma_grad, sigma_hess) used by the client.
    """
    sg = float(sigma_grad)
    sh = float(sigma_hess)
    if not math.isfinite(sg) or sg <= 0.0 or not math.isfinite(sh) or sh <= 0.0:
        raise ValueError(f"Noise scales must be finite and > 0, got sigma_grad={sigma_grad!r}, sigma_hess={sigma_hess!r}.")

    dg_add, dh_add = compute_mechanism_a_sensitivities(num_trees, clip_grad, clip_hess, adjacency="add_remove")
    dg_rep, dh_rep = compute_mechanism_a_sensitivities(num_trees, clip_grad, clip_hess, adjacency="replacement")

    rho_g_add = 0.5 * ((dg_add / sg) ** 2)
    rho_h_add = 0.5 * ((dh_add / sh) ** 2)
    rho_add = rho_g_add + rho_h_add

    rho_g_rep = 0.5 * ((dg_rep / sg) ** 2)
    rho_h_rep = 0.5 * ((dh_rep / sh) ** 2)
    rho_rep = rho_g_rep + rho_h_rep

    return {
        "rho_grad_add_remove": float(rho_g_add),
        "rho_hess_add_remove": float(rho_h_add),
        "rho_attempt_add_remove": float(rho_add),
        "rho_grad_intra_replacement": float(rho_g_rep),
        "rho_hess_intra_replacement": float(rho_h_rep),
        "rho_attempt_intra_replacement": float(rho_rep),
    }


def solve_effective_noise_multiplier(
    target_epsilon: float,
    delta: float = DEFAULT_DP_DELTA,
    max_authorized_attempts: int = 3,
    grad_rdp_share: float = DEFAULT_DP_GRAD_RDP_SHARE,
    orders: Iterable[float] = DENSE_RDP_ORDERS,
    max_rounding_steps: int = DEFAULT_DP_MAX_CALIBRATION_ROUND_STEPS,
    num_trees_verify: Optional[int] = None,
    clip_grad_verify: float = DEFAULT_DP_CLIP_GRAD,
    clip_hess_verify: float = DEFAULT_DP_CLIP_HESS,
    adjacency_verify: str = DEFAULT_DP_PRIVACY_ADJACENCY,
) -> Dict[str, Any]:
    """
    Calibrates minimum `m_eff` achieving `epsilon_accounted <= target_epsilon` over
    `max_authorized_attempts` attempts at `(delta, DENSE_RDP_ORDERS)`.

    Implements the frozen iterative upward IEEE-754 tightening loop using
    `_runtime_accumulated_s` (and optionally also checking physical `(sigma_g, sigma_h)`
    summation when `num_trees_verify` is supplied) so zero ULP undershoot can occur.
    """
    eps_t = float(target_epsilon)
    delta_f = float(delta)
    m_max = int(max_authorized_attempts)
    wg = float(grad_rdp_share)
    if not math.isfinite(eps_t) or eps_t <= 0.0:
        raise ValueError(f"target_epsilon must be finite and > 0, got {target_epsilon!r}.")
    if m_max <= 0:
        raise ValueError(f"max_authorized_attempts must be >= 1, got {max_authorized_attempts!r}.")
    if not math.isfinite(wg) or not (0.0 < wg < 1.0):
        raise ValueError(f"grad_rdp_share must lie strictly in (0, 1), got {grad_rdp_share!r}.")

    wh = 1.0 - wg
    orders_arr = np.asarray(list(orders) if not isinstance(orders, np.ndarray) else orders, dtype=np.float64)

    def _f(m: float) -> float:
        eps_val, _ = rdp_to_dp(float(m_max) / (2.0 * float(m) * float(m)), orders=orders_arr, delta=delta_f)
        return eps_val - eps_t

    lo = 0.01
    while _f(lo) < 0.0:
        lo *= 0.5
        if lo < 1e-12:
            raise RuntimeError("ERR_DP_CALIBRATION_FAILED: lower noise bracket underflowed.")
    hi = 100.0
    while _f(hi) > 0.0:
        hi *= 2.0
        if not math.isfinite(hi) or hi > 1e12:
            raise RuntimeError("ERR_DP_CALIBRATION_FAILED: upper noise bracket overflowed.")

    if _scipy_brentq is not None:
        m = float(_scipy_brentq(_f, lo, hi, xtol=1e-12))
    else:  # pragma: no cover
        m = _bisect_monotone_root(_f, lo, hi, xtol=1e-12)

    if not math.isfinite(m) or m <= 0.0:
        raise RuntimeError(f"ERR_DP_CALIBRATION_FAILED: solver produced invalid m_eff={m!r}.")

    # Optional physical check against actual sigma_G, sigma_H ratio under calibration adjacency
    use_phys_check = num_trees_verify is not None
    if use_phys_check:
        dg_cal, dh_cal = compute_mechanism_a_sensitivities(
            int(num_trees_verify),
            clip_grad=clip_grad_verify,
            clip_hess=clip_hess_verify,
            adjacency=adjacency_verify,
        )

    steps = 0
    step_limit = int(max_rounding_steps)
    while True:
        s_acc = _runtime_accumulated_s(m, m_max, wg, wh)
        eps_chk, alpha_star = rdp_to_dp(s_acc, orders=orders_arr, delta=delta_f)
        phys_ok = True
        if use_phys_check:
            sg_chk, sh_chk, _, _ = derive_component_noise_scales(m, dg_cal, dh_cal, wg)
            dg_rel, dh_rel = compute_mechanism_a_sensitivities(
                int(num_trees_verify),
                clip_grad=clip_grad_verify,
                clip_hess=clip_hess_verify,
                adjacency=adjacency_verify,
            )
            rho_phys = 0.5 * ((dg_rel / sg_chk) ** 2) + 0.5 * ((dh_rel / sh_chk) ** 2)
            s_phys = 0.0
            for _ in range(m_max):
                s_phys += rho_phys
            eps_phys, _ = rdp_to_dp(s_phys, orders=orders_arr, delta=delta_f)
            phys_ok = eps_phys <= eps_t
        if eps_chk <= eps_t and phys_ok:
            break
        m = math.nextafter(m, math.inf)
        steps += 1
        if not math.isfinite(m) or steps > step_limit:
            raise RuntimeError("ERR_DP_CALIBRATION_FAILED: could not certify budget within max steps.")

    m_g = m / math.sqrt(wg)
    m_h = m / math.sqrt(wh)
    rho_step = (0.5 / (m_g * m_g)) + (0.5 / (m_h * m_h))
    return {
        "m_eff": float(m),
        "m_grad": float(m_g),
        "m_hess": float(m_h),
        "rho_attempt": float(rho_step),
        "s_horizon": float(s_acc),
        "certified_epsilon": float(eps_chk),
        "optimal_order": float(alpha_star),
        "ulp_rounding_steps": int(steps),
    }


@dataclass(frozen=True)
class DPMechanismConfig:
    """Validated C2.4B-1 Mechanism A Differential Privacy specification."""

    dp_enabled: bool = True
    mechanism: str = DEFAULT_DP_MECHANISM
    accountant: str = DEFAULT_DP_ACCOUNTANT
    privacy_adjacency: str = DEFAULT_DP_PRIVACY_ADJACENCY
    target_epsilon: float = 4.0
    delta: float = DEFAULT_DP_DELTA
    num_trees: int = 50
    max_authorized_attempts: int = 3
    clip_grad: float = DEFAULT_DP_CLIP_GRAD
    clip_hess: float = DEFAULT_DP_CLIP_HESS
    grad_rdp_share: float = DEFAULT_DP_GRAD_RDP_SHARE
    rng_mode: str = DEFAULT_DP_RNG_MODE
    reproducible_research_seed: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mechanism", normalize_dp_mechanism(self.mechanism))
        object.__setattr__(
            self,
            "privacy_adjacency",
            normalize_dp_privacy_adjacency(self.privacy_adjacency),
        )

    def validate(self) -> "DPMechanismConfig":
        if not self.dp_enabled:
            raise ValueError("DPMechanismConfig requires dp_enabled=True.")
        if normalize_dp_mechanism(self.mechanism) != DEFAULT_DP_MECHANISM:
            raise ValueError(
                f"Unsupported DP mechanism {self.mechanism!r}; only {DEFAULT_DP_MECHANISM!r} is authorized."
            )
        if self.accountant != DEFAULT_DP_ACCOUNTANT:
            raise ValueError(
                f"Unsupported DP accountant {self.accountant!r}; only {DEFAULT_DP_ACCOUNTANT!r} is authorized."
            )
        if normalize_dp_privacy_adjacency(self.privacy_adjacency) not in VALID_DP_PRIVACY_ADJACENCIES:
            raise ValueError(
                f"Unsupported privacy_adjacency {self.privacy_adjacency!r}; must be in {VALID_DP_PRIVACY_ADJACENCIES}."
            )
        if not math.isfinite(float(self.target_epsilon)) or float(self.target_epsilon) <= 0.0:
            raise ValueError(f"target_epsilon must be finite and > 0, got {self.target_epsilon!r}.")
        if not math.isfinite(float(self.delta)) or not (0.0 < float(self.delta) < 1.0):
            raise ValueError(f"delta must lie strictly in (0, 1), got {self.delta!r}.")
        if int(self.num_trees) <= 0:
            raise ValueError(f"num_trees must be positive, got {self.num_trees!r}.")
        if int(self.max_authorized_attempts) <= 0:
            raise ValueError(f"max_authorized_attempts must be positive, got {self.max_authorized_attempts!r}.")
        if not math.isfinite(float(self.clip_grad)) or float(self.clip_grad) <= 0.0:
            raise ValueError(f"clip_grad must be finite and > 0, got {self.clip_grad!r}.")
        if not math.isfinite(float(self.clip_hess)) or float(self.clip_hess) <= 0.0:
            raise ValueError(f"clip_hess must be finite and > 0, got {self.clip_hess!r}.")
        if not math.isfinite(float(self.grad_rdp_share)) or not (0.0 < float(self.grad_rdp_share) < 1.0):
            raise ValueError(f"grad_rdp_share must lie strictly in (0, 1), got {self.grad_rdp_share!r}.")
        if self.rng_mode not in VALID_DP_RNG_MODES:
            raise ValueError(f"Invalid rng_mode {self.rng_mode!r}; expected one of {VALID_DP_RNG_MODES}.")
        if self.rng_mode == "csprng_os" and self.reproducible_research_seed is not None:
            raise ValueError("ERR_DP_CONTRACT_MISMATCH: reproducible_research_seed is forbidden when rng_mode='csprng_os'.")
        if self.rng_mode == "reproducible_research_seed" and self.reproducible_research_seed is None:
            raise ValueError("reproducible_research_seed integer must be provided when rng_mode='reproducible_research_seed'.")
        return self

    def calibrate(self) -> Dict[str, Any]:
        """Calibrates m_eff and physical noise scales (sigma_grad, sigma_hess) for this contract."""
        self.validate()
        dg_cal, dh_cal = compute_mechanism_a_sensitivities(
            num_trees=self.num_trees,
            clip_grad=self.clip_grad,
            clip_hess=self.clip_hess,
            adjacency=self.privacy_adjacency,
        )
        solved = solve_effective_noise_multiplier(
            target_epsilon=self.target_epsilon,
            delta=self.delta,
            max_authorized_attempts=self.max_authorized_attempts,
            grad_rdp_share=self.grad_rdp_share,
            num_trees_verify=self.num_trees,
            clip_grad_verify=self.clip_grad,
            clip_hess_verify=self.clip_hess,
            adjacency_verify=self.privacy_adjacency,
        )
        sigma_g, sigma_h, m_g, m_h = derive_component_noise_scales(
            m_eff=solved["m_eff"],
            delta_g_2=dg_cal,
            delta_h_2=dh_cal,
            grad_rdp_share=self.grad_rdp_share,
        )
        weights = compute_attempt_rdp_weights(
            num_trees=self.num_trees,
            clip_grad=self.clip_grad,
            clip_hess=self.clip_hess,
            sigma_grad=sigma_g,
            sigma_hess=sigma_h,
        )
        return {
            **solved,
            "privacy_adjacency": self.privacy_adjacency,
            "num_trees": int(self.num_trees),
            "clip_grad": float(self.clip_grad),
            "clip_hess": float(self.clip_hess),
            "delta_g_2": float(dg_cal),
            "delta_h_2": float(dh_cal),
            "sigma_grad": float(sigma_g),
            "sigma_hess": float(sigma_h),
            "m_grad": float(m_g),
            "m_hess": float(m_h),
            **weights,
        }


class NPARDPAccountant:
    """
    Stateful run-level RDP accountant tracking exact spent attempts and enforcing
    fail-closed pre-flight authorization prior to attempt dispatch.

    Accounts simultaneously under both `add_remove` and `intra_replacement` neighboring
    relations from the physical noise scales `(sigma_grad, sigma_hess)`.
    """

    def __init__(
        self,
        config: DPMechanismConfig,
        initial_attempts_spent: int = 0,
        initial_s_add_remove: float = 0.0,
        initial_s_intra_replacement: float = 0.0,
        ledger_entries: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.config = config.validate()
        self.calibration = self.config.calibrate()
        self.orders = DENSE_RDP_ORDERS.copy()
        self.attempts_spent: int = int(initial_attempts_spent)
        self.s_add_remove: float = float(initial_s_add_remove)
        self.s_intra_replacement: float = float(initial_s_intra_replacement)
        self.entries: List[Dict[str, Any]] = list(ledger_entries) if ledger_entries is not None else []
        if self.attempts_spent < 0 or self.s_add_remove < 0.0 or self.s_intra_replacement < 0.0:
            raise ValueError("Initial accountant accumulators cannot be negative.")

    @property
    def sigma_grad(self) -> float:
        return float(self.calibration["sigma_grad"])

    @property
    def sigma_hess(self) -> float:
        return float(self.calibration["sigma_hess"])

    @property
    def m_eff(self) -> float:
        return float(self.calibration["m_eff"])

    @property
    def rho_attempt_active(self) -> float:
        if self.config.privacy_adjacency == "add_remove":
            return float(self.calibration["rho_attempt_add_remove"])
        return float(self.calibration["rho_attempt_intra_replacement"])

    @property
    def s_active(self) -> float:
        if self.config.privacy_adjacency == "add_remove":
            return float(self.s_add_remove)
        return float(self.s_intra_replacement)

    def current_epsilon(self, adjacency: Optional[str] = None) -> Tuple[float, float]:
        adj = (
            normalize_dp_privacy_adjacency(self.config.privacy_adjacency)
            if adjacency is None
            else normalize_dp_privacy_adjacency(adjacency)
        )
        if adj == "add_remove":
            return rdp_to_dp(self.s_add_remove, orders=self.orders, delta=self.config.delta)
        return rdp_to_dp(self.s_intra_replacement, orders=self.orders, delta=self.config.delta)

    def can_authorize_attempt(self) -> Tuple[bool, str, Dict[str, float]]:
        """
        Fail-closed pre-flight budget check prior to dispatching or executing an attempt.
        Enforces both `attempts_spent + 1 <= max_authorized_attempts` and strict
        `eps_projected <= target_epsilon`.
        """
        next_attempt_count = self.attempts_spent + 1
        next_s_add = self.s_add_remove + float(self.calibration["rho_attempt_add_remove"])
        next_s_rep = self.s_intra_replacement + float(self.calibration["rho_attempt_intra_replacement"])
        eps_add_proj, opt_add = rdp_to_dp(next_s_add, orders=self.orders, delta=self.config.delta)
        eps_rep_proj, opt_rep = rdp_to_dp(next_s_rep, orders=self.orders, delta=self.config.delta)

        proj_active = eps_add_proj if self.config.privacy_adjacency == "add_remove" else eps_rep_proj
        proj = {
            "next_attempts_spent": float(next_attempt_count),
            "projected_s_add_remove": float(next_s_add),
            "projected_s_intra_replacement": float(next_s_rep),
            "projected_epsilon_add_remove": float(eps_add_proj),
            "projected_epsilon_intra_replacement": float(eps_rep_proj),
            "projected_optimal_order_add_remove": float(opt_add),
            "projected_optimal_order_intra_replacement": float(opt_rep),
        }

        if next_attempt_count > int(self.config.max_authorized_attempts):
            return (
                False,
                f"ERR_DP_BUDGET_EXHAUSTED: attempt horizon {self.config.max_authorized_attempts} exceeded.",
                proj,
            )
        if proj_active > float(self.config.target_epsilon):
            return (
                False,
                (
                    f"ERR_DP_BUDGET_EXHAUSTED: projected epsilon={proj_active:.6f} exceeds "
                    f"target_epsilon={float(self.config.target_epsilon):.6f}."
                ),
                proj,
            )
        return True, "AUTHORIZED", proj

    def record_attempt(
        self,
        round_id: int,
        attempt_id: int,
        outcome: str,
        disclosed_clients: Iterable[str] = (),
        note: str = "",
    ) -> Dict[str, Any]:
        """
        Unconditionally charges one Mechanism A attempt. Must be called for accepted,
        rejected, incomplete, timed-out, or abandoned attempts once client computation
        could have executed or been requested. Zero refunds.
        """
        ok, reason, _ = self.can_authorize_attempt()
        if not ok:
            raise RuntimeError(reason)

        rho_add = float(self.calibration["rho_attempt_add_remove"])
        rho_rep = float(self.calibration["rho_attempt_intra_replacement"])
        self.attempts_spent += 1
        self.s_add_remove += rho_add
        self.s_intra_replacement += rho_rep

        eps_add, ord_add = rdp_to_dp(self.s_add_remove, orders=self.orders, delta=self.config.delta)
        eps_rep, ord_rep = rdp_to_dp(self.s_intra_replacement, orders=self.orders, delta=self.config.delta)
        eps_active = eps_add if self.config.privacy_adjacency == "add_remove" else eps_rep
        if eps_active > float(self.config.target_epsilon):
            raise RuntimeError(
                f"ERR_DP_BUDGET_EXHAUSTED: cumulative epsilon={eps_active:.6f} exceeded target={self.config.target_epsilon:.6f}."
            )

        entry = {
            "attempt_seq": int(self.attempts_spent),
            "round_id": int(round_id),
            "attempt_id": int(attempt_id),
            "outcome": str(outcome),
            "disclosed_clients": [str(c) for c in disclosed_clients],
            "rho_attempt_add_remove": float(rho_add),
            "rho_attempt_intra_replacement": float(rho_rep),
            "cumulative_s_add_remove": float(self.s_add_remove),
            "cumulative_s_intra_replacement": float(self.s_intra_replacement),
            "cumulative_epsilon_add_remove": float(eps_add),
            "optimal_order_add_remove": float(ord_add),
            "cumulative_epsilon_intra_replacement": float(eps_rep),
            "optimal_order_intra_replacement": float(ord_rep),
            "note": str(note),
        }
        self.entries.append(entry)
        return dict(entry)

    def snapshot(self) -> Dict[str, Any]:
        eps_add, ord_add = self.current_epsilon("add_remove")
        eps_rep, ord_rep = self.current_epsilon("intra_replacement")
        return {
            "mechanism": self.config.mechanism,
            "accountant": self.config.accountant,
            "privacy_adjacency": self.config.privacy_adjacency,
            "target_epsilon": float(self.config.target_epsilon),
            "delta": float(self.config.delta),
            "num_trees": int(self.config.num_trees),
            "max_authorized_attempts": int(self.config.max_authorized_attempts),
            "attempts_spent": int(self.attempts_spent),
            "attempts_remaining": int(self.config.max_authorized_attempts - self.attempts_spent),
            "clip_grad": float(self.config.clip_grad),
            "clip_hess": float(self.config.clip_hess),
            "grad_rdp_share": float(self.config.grad_rdp_share),
            "rng_mode": self.config.rng_mode,
            "m_eff": float(self.m_eff),
            "sigma_grad": float(self.sigma_grad),
            "sigma_hess": float(self.sigma_hess),
            "rho_attempt_add_remove": float(self.calibration["rho_attempt_add_remove"]),
            "rho_attempt_intra_replacement": float(self.calibration["rho_attempt_intra_replacement"]),
            "cumulative_s_add_remove": float(self.s_add_remove),
            "cumulative_s_intra_replacement": float(self.s_intra_replacement),
            "cumulative_epsilon_add_remove": float(eps_add),
            "optimal_order_add_remove": float(ord_add),
            "cumulative_epsilon_intra_replacement": float(eps_rep),
            "optimal_order_intra_replacement": float(ord_rep),
            "rdp_orders_count": int(self.orders.size),
            "entries": [dict(e) for e in self.entries],
        }
