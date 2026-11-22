"""
SAFARI — NPA Federated Learning Leaf Interface & Occupancy Contract.
Defines invariants, leaf-routing inspection, and interface contracts for
gradient/Hessian sufficient statistics across fixed-topology LightGBM ensembles.
"""

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def parse_ensemble_leaf_counts(booster_or_text: Any) -> List[int]:
    """
    Extracts the list of leaf counts per tree from a LightGBM Booster or model text dump.
    Returns:
        leaf_counts: List of integers where leaf_counts[t] is the number of leaves in tree t.
    """
    if hasattr(booster_or_text, "model_to_string"):
        model_str = booster_or_text.model_to_string()
    elif isinstance(booster_or_text, str):
        model_str = booster_or_text
    else:
        raise TypeError(f"Expected Booster or str, got {type(booster_or_text)}")

    leaf_counts: List[int] = []
    in_tree = False
    for line in model_str.split("\n"):
        line = line.strip()
        if line.startswith("Tree="):
            in_tree = True
        elif in_tree and line.startswith("num_leaves="):
            num_l = int(line.split("=")[1].strip())
            leaf_counts.append(num_l)
            in_tree = False
    return leaf_counts


def inspect_ensemble_topology(booster_or_text: Any) -> Dict[str, Any]:
    """
    Inspects and returns ensemble topology metadata:
      - num_trees: Number of trees T.
      - total_leaves: Total leaf count L = sum(leaf_counts).
      - leaf_counts: List of leaf counts [L_0, ..., L_{T-1}].
      - tree_offsets: Cumulative starting index for each tree in stacked vector.
      - mean_leaves_per_tree: L / T.
    """
    leaf_counts = parse_ensemble_leaf_counts(booster_or_text)
    num_trees = len(leaf_counts)
    total_leaves = sum(leaf_counts)
    offsets = np.cumsum([0] + leaf_counts[:-1]).tolist() if leaf_counts else []

    return {
        "num_trees": num_trees,
        "total_leaves": total_leaves,
        "leaf_counts": leaf_counts,
        "tree_offsets": offsets,
        "min_leaves_per_tree": min(leaf_counts) if leaf_counts else 0,
        "max_leaves_per_tree": max(leaf_counts) if leaf_counts else 0,
        "mean_leaves_per_tree": float(total_leaves / num_trees) if num_trees > 0 else 0.0,
    }


def compute_stacked_leaf_occupancy(
    booster: Any, X: pd.DataFrame
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Routes records in X through all trees in the booster, computing exact sample counts
    for every leaf coordinate across the ensemble.

    Mathematical Invariant:
      Every applicant routes to exactly ONE leaf in EACH of the T trees.
      Therefore, total applicant-to-leaf assignments across all leaves = N * T.
      Correct mean occupancy across all L leaves: (N * T) / L.

    Returns:
        occupancy: 1D numpy array of length L containing record counts for each leaf coordinate.
        stats: Dictionary containing verified summary statistics.
    """
    n_samples = len(X)
    topo = inspect_ensemble_topology(booster)
    num_trees = topo["num_trees"]
    total_leaves = topo["total_leaves"]
    leaf_counts = topo["leaf_counts"]

    if n_samples == 0:
        zeros_occ = np.zeros(total_leaves, dtype=np.int64)
        return zeros_occ, {
            "n_samples": 0,
            "total_leaves": total_leaves,
            "total_assignments": 0,
            "mean_occupancy": 0.0,
            "median_occupancy": 0.0,
            "min_occupancy": 0,
            "max_occupancy": 0,
            "empty_leaves": total_leaves,
            "sparse_lt_5": total_leaves,
            "sparse_lt_10": total_leaves,
            "sparse_lt_50": total_leaves,
        }

    # Predict leaf routing indices: shape (N, T)
    leaf_matrix = booster.predict(X, pred_leaf=True)
    if leaf_matrix.ndim == 1:
        leaf_matrix = leaf_matrix[:, None]

    occupancy_list: List[np.ndarray] = []
    for t_idx, n_l in enumerate(leaf_counts):
        counts_t = np.bincount(leaf_matrix[:, t_idx], minlength=n_l).astype(np.int64)
        if len(counts_t) > n_l:
            # In case bincount returned more than n_l (should not happen with valid model)
            counts_t = counts_t[:n_l]
        occupancy_list.append(counts_t)

    stacked_occupancy = np.concatenate(occupancy_list, axis=0)

    # Verification: sum of stacked occupancy must equal n_samples * num_trees
    total_assignments = int(stacked_occupancy.sum())
    expected_assignments = n_samples * num_trees
    if total_assignments != expected_assignments:
        raise ValueError(
            f"Occupancy conservation invariant violated: sum={total_assignments}, expected={expected_assignments}."
        )

    correct_mean_occupancy = float(total_assignments / total_leaves)

    stats = {
        "n_samples": n_samples,
        "total_leaves": total_leaves,
        "num_trees": num_trees,
        "total_assignments": total_assignments,
        "correct_mean_occupancy": correct_mean_occupancy,
        "median_occupancy": float(np.median(stacked_occupancy)),
        "min_occupancy": int(stacked_occupancy.min()),
        "max_occupancy": int(stacked_occupancy.max()),
        "empty_leaves": int((stacked_occupancy == 0).sum()),
        "sparse_lt_5": int((stacked_occupancy < 5).sum()),
        "sparse_lt_10": int((stacked_occupancy < 10).sum()),
        "sparse_lt_20": int((stacked_occupancy < 20).sum()),
        "sparse_lt_50": int((stacked_occupancy < 50).sum()),
    }

    return stacked_occupancy, stats


def validate_leaf_statistics_contract(
    occupancy: Optional[np.ndarray],
    grad_sums: np.ndarray,
    hess_sums: np.ndarray,
    total_leaves: Optional[int] = None,
    validation_mode: str = "exact",
) -> Tuple[bool, List[str]]:
    """
    Validates that a client's local leaf sufficient statistics comply with the NPA FL contract:
      1. validation_mode is 'exact' (non-private unnoised) or 'dp_noisy' (post-projection DP).
      2. grad_sums and hess_sums are numeric, non-bool 1D arrays of matching length L (> 0).
      3. If total_leaves is provided, len == total_leaves.
      4. All arrays contain only finite values (no NaN, Inf, -Inf).
      5. hess_sums entries are non-negative floats (H_l >= 0.0).
      6. Note on saturated predictions & DP:
         - H_l == 0.0 with G_l != 0.0 IS mathematically valid when occupancy > 0 (e.g.,
           float64 logistic saturation z = +/-800 giving p in {0, 1}, h = w*p*(1-p) = 0,
           g = w*(p - y) != 0) OR under dp_noisy post-projection (H_tilde = max(0, ...)).
      7. STRICT ZERO-OCCUPANCY INVARIANT (validation_mode == 'exact' when occupancy provided):
         Where occupancy[l] == 0:
           grad_sums[l] == 0.0 and hess_sums[l] == 0.0.
         (In 'dp_noisy' mode, unnoised occupancy rules are not applied.)

    Returns:
        is_valid: bool indicating contract compliance.
        errors: List of descriptive error strings if any violations are found.
    """
    errors: List[str] = []

    if validation_mode not in ("exact", "dp_noisy"):
        errors.append(f"Unsupported validation_mode '{validation_mode}'; expected 'exact' or 'dp_noisy'.")
        return False, errors

    g = np.asarray(grad_sums)
    h = np.asarray(hess_sums)

    if g.dtype == np.bool_ or not np.issubdtype(g.dtype, np.number):
        errors.append(f"Gradient array must be numeric (non-bool), got dtype {g.dtype}.")
    if h.dtype == np.bool_ or not np.issubdtype(h.dtype, np.number):
        errors.append(f"Hessian array must be numeric (non-bool), got dtype {h.dtype}.")
    if errors:
        return False, errors

    if g.ndim != 1 or h.ndim != 1:
        errors.append(f"grad_sums and hess_sums must be 1D; got g.ndim={g.ndim}, h.ndim={h.ndim}")
        return False, errors

    L = len(g)
    if len(h) != L:
        errors.append(f"Array length mismatch: g={L}, h={len(h)}")

    if total_leaves is not None and L != total_leaves:
        errors.append(f"Expected length {total_leaves}, got {L}")

    g_f = g.astype(np.float64, copy=False)
    h_f = h.astype(np.float64, copy=False)

    if not np.all(np.isfinite(g_f)):
        errors.append("Non-finite values detected in gradient array.")
    if not np.all(np.isfinite(h_f)):
        errors.append("Non-finite values detected in Hessian array.")

    if validation_mode == "exact" and np.any(h_f < 0.0):
        errors.append("Negative Hessian values detected.")

    if occupancy is not None:
        occ = np.asarray(occupancy)
        if occ.dtype == np.bool_ or not np.issubdtype(occ.dtype, np.integer):
            errors.append(f"Occupancy array must have integer dtype (non-bool), got dtype {occ.dtype}.")
        elif occ.ndim != 1:
            errors.append(f"Occupancy array must be 1D; got occ.ndim={occ.ndim}")
        else:
            if len(occ) != L:
                errors.append(f"Array length mismatch: occ={len(occ)}, g={L}, h={len(h)}")
            if np.any(occ < 0):
                errors.append("Negative values detected in occupancy array.")
            elif validation_mode == "exact" and len(occ) == L:
                # Strict Zero-Occupancy Invariant for exact unnoised statistics
                empty_mask = occ == 0
                if np.any(empty_mask):
                    non_zero_g_on_empty = np.abs(g_f[empty_mask]) > 1e-12
                    if np.any(non_zero_g_on_empty):
                        bad_indices = np.where(empty_mask)[0][non_zero_g_on_empty]
                        errors.append(
                            f"Zero-occupancy violation: {len(bad_indices)} empty leaves have non-zero gradient (e.g. index {bad_indices[0]})."
                        )

                    non_zero_h_on_empty = np.abs(h_f[empty_mask]) > 1e-12
                    if np.any(non_zero_h_on_empty):
                        bad_indices = np.where(empty_mask)[0][non_zero_h_on_empty]
                        errors.append(
                            f"Zero-occupancy violation: {len(bad_indices)} empty leaves have non-zero Hessian (e.g. index {bad_indices[0]})."
                        )

    is_valid = len(errors) == 0
    return is_valid, errors


def aggregate_leaf_sufficient_statistics(
    client_grad_sums: List[np.ndarray],
    client_hess_sums: List[np.ndarray],
    l2_reg: float = 10.0,
    step_size: float = 0.05,
    validation_mode: str = "exact",
    client_occupancies: Optional[List[np.ndarray]] = None,
    hess_floor: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Performs numerically safe server-side leaf sufficient-statistics aggregation:
      G_{global, l} = sum_k G_{k, l}
      H_{global, l} = sum_k H_{k, l}
      H_eff_l       = max(H_{global, l}, hess_floor)   (when hess_floor > 0.0 or validation_mode='dp_noisy')
      denom_l       = H_eff_l + l2_reg
      delta_v_l     = -step_size * G_{global, l} / denom_l   if denom_l > 0 and G_{global, l} != 0
                    = 0.0                                     if G_{global, l} == 0 (including denom_l == 0)

    Raises ValueError if any leaf has denom_l <= 0 alongside a non-zero gradient
    G_{global, l} != 0, preventing silent update drops or divide-by-zero NaNs.

    Permits H_{k, l} == 0 with G_{k, l} != 0 in validation_mode='exact', and permits
    arbitrary finite signed noised H_{k, l} in validation_mode='dp_noisy' (while still
    rejecting negative exact Hessians in validation_mode='exact', NaN/Inf, invalid
    dimensions, and exact empty-leaf nonzero sums when client_occupancies are provided).

    Returns:
        G_global: Stacked global gradient sum vector (L,).
        H_global: Stacked global Hessian sum vector (L,).
        delta_v: Safe leaf delta update vector (L,).
    """
    if validation_mode not in ("exact", "dp_noisy"):
        raise ValueError(f"Unsupported validation_mode '{validation_mode}'; expected 'exact' or 'dp_noisy'.")

    if isinstance(l2_reg, bool) or not isinstance(l2_reg, (int, float, np.number)):
        raise ValueError(f"l2_reg must be a finite real number, got {type(l2_reg)}.")
    l2_reg_f = float(l2_reg)
    if not np.isfinite(l2_reg_f) or l2_reg_f < 0.0:
        raise ValueError(f"l2_reg must be finite and non-negative (>= 0.0), got {l2_reg}.")

    if isinstance(step_size, bool) or not isinstance(step_size, (int, float, np.number)):
        raise ValueError(f"step_size must be a finite real number, got {type(step_size)}.")
    step_size_f = float(step_size)
    if not np.isfinite(step_size_f) or step_size_f <= 0.0:
        raise ValueError(f"step_size must be finite and strictly positive (> 0.0), got {step_size}.")

    if isinstance(hess_floor, bool) or not isinstance(hess_floor, (int, float, np.number)):
        raise ValueError(f"hess_floor must be a finite real number, got {type(hess_floor)}.")
    hess_floor_f = float(hess_floor)
    if not np.isfinite(hess_floor_f) or hess_floor_f < 0.0:
        raise ValueError(f"hess_floor must be finite and non-negative (>= 0.0), got {hess_floor}.")

    if validation_mode == "dp_noisy" and client_occupancies is not None:
        raise ValueError("client_occupancies must not be supplied in 'dp_noisy' validation_mode.")

    if not isinstance(client_grad_sums, (list, tuple)) or not isinstance(client_hess_sums, (list, tuple)):
        raise ValueError("client_grad_sums and client_hess_sums must be lists or tuples of 1D arrays.")

    K = len(client_grad_sums)
    if K == 0 or len(client_hess_sums) != K:
        raise ValueError("Must provide matching non-empty client gradient and Hessian lists.")

    if client_occupancies is not None:
        if not isinstance(client_occupancies, (list, tuple)) or len(client_occupancies) != K:
            raise ValueError("client_occupancies must be a list or tuple matching client_grad_sums length.")

    validated_grads: List[np.ndarray] = []
    validated_hess: List[np.ndarray] = []
    L: Optional[int] = None

    for k in range(K):
        occ_k = client_occupancies[k] if client_occupancies is not None else None
        raw_g = np.asarray(client_grad_sums[k])
        raw_h = np.asarray(client_hess_sums[k])
        if raw_g.dtype == np.bool_ or not np.issubdtype(raw_g.dtype, np.number):
            raise ValueError(f"Client {k} gradient array must be numeric, got dtype {raw_g.dtype}.")
        if raw_h.dtype == np.bool_ or not np.issubdtype(raw_h.dtype, np.number):
            raise ValueError(f"Client {k} Hessian array must be numeric, got dtype {raw_h.dtype}.")

        g_k = raw_g.astype(np.float64, copy=False)
        h_k = raw_h.astype(np.float64, copy=False)

        if g_k.ndim != 1 or h_k.ndim != 1:
            raise ValueError(
                f"Client {k} gradient/Hessian arrays must be 1D; got g.ndim={g_k.ndim}, h.ndim={h_k.ndim}."
            )
        if len(g_k) == 0 or len(g_k) != len(h_k):
            raise ValueError(
                f"Client {k} gradient/Hessian arrays must have matching non-zero length; got {len(g_k)} and {len(h_k)}."
            )
        if L is None:
            L = len(g_k)
        elif len(g_k) != L:
            raise ValueError(f"Client {k} length {len(g_k)} does not match expected leaf count {L}.")

        is_ok, errs = validate_leaf_statistics_contract(
            occupancy=occ_k,
            grad_sums=g_k,
            hess_sums=h_k,
            total_leaves=L,
            validation_mode=validation_mode,
        )
        if not is_ok:
            raise ValueError(f"Client {k} failed leaf statistics validation ({validation_mode}): {'; '.join(errs)}")

        validated_grads.append(g_k)
        validated_hess.append(h_k)

    G_global = np.sum(validated_grads, axis=0, dtype=np.float64)
    H_global = np.sum(validated_hess, axis=0, dtype=np.float64)

    # Mechanism A aggregation: clamp summed Hessian with nonnegative floor ONCE, then add l2_reg ONCE.
    H_effective = (
        np.maximum(H_global, hess_floor_f)
        if (hess_floor_f > 0.0 or validation_mode == "dp_noisy")
        else H_global
    )
    denom = H_effective + l2_reg_f
    nonzero_signal = G_global != 0.0
    zero_denom_with_signal = (denom <= 0.0) & nonzero_signal
    if np.any(zero_denom_with_signal):
        bad_idx = int(np.where(zero_denom_with_signal)[0][0])
        raise ValueError(
            f"Zero denominator (H_global + l2_reg == {denom[bad_idx]}) with non-zero global gradient "
            f"({G_global[bad_idx]}) at leaf index {bad_idx}; cannot compute unregularized Newton step."
        )

    delta_v = np.zeros(L, dtype=np.float64)
    active_mask = (denom > 0.0) & nonzero_signal
    if np.any(active_mask):
        delta_v[active_mask] = -step_size_f * (G_global[active_mask] / denom[active_mask])

    if not np.all(np.isfinite(delta_v)):
        raise RuntimeError("Non-finite leaf updates produced during aggregation.")

    return G_global, H_global, delta_v


def extract_booster(model_or_booster: Any) -> Any:
    """
    Extracts an underlying LightGBM Booster from an LGBMClassifier/wrapper or returns
    the Booster directly if already a native LightGBM Booster.
    """
    import lightgbm as lgb

    if isinstance(model_or_booster, lgb.Booster):
        return model_or_booster
    if hasattr(model_or_booster, "booster_") and isinstance(model_or_booster.booster_, lgb.Booster):
        return model_or_booster.booster_
    if hasattr(model_or_booster, "_Booster") and isinstance(model_or_booster._Booster, lgb.Booster):
        return model_or_booster._Booster
    raise TypeError(
        f"Expected lightgbm.Booster or sklearn LightGBM wrapper with .booster_, got {type(model_or_booster)}."
    )


def tree_leaf_to_flat_index(
    tree_idx: int, leaf_idx: int, topology: Dict[str, Any]
) -> int:
    """Maps a (tree_idx, local leaf_idx) pair to its flattened global leaf coordinate in [0, L)."""
    num_trees = int(topology["num_trees"])
    if tree_idx < 0 or tree_idx >= num_trees:
        raise IndexError(f"tree_idx {tree_idx} out of bounds [0, {num_trees}).")
    n_leaves = int(topology["leaf_counts"][tree_idx])
    if leaf_idx < 0 or leaf_idx >= n_leaves:
        raise IndexError(f"leaf_idx {leaf_idx} out of bounds [0, {n_leaves}) for tree {tree_idx}.")
    return int(topology["tree_offsets"][tree_idx]) + int(leaf_idx)


def flat_to_tree_leaf_index(
    flat_idx: int, topology: Dict[str, Any]
) -> Tuple[int, int]:
    """Maps a flattened global leaf coordinate in [0, L) back to (tree_idx, local leaf_idx)."""
    total_leaves = int(topology["total_leaves"])
    if flat_idx < 0 or flat_idx >= total_leaves:
        raise IndexError(f"flat_idx {flat_idx} out of bounds [0, {total_leaves}).")
    offsets = np.asarray(topology["tree_offsets"], dtype=np.int64)
    tree_idx = int(np.searchsorted(offsets, flat_idx, side="right") - 1)
    leaf_idx = int(flat_idx - offsets[tree_idx])
    return tree_idx, leaf_idx


def flatten_leaf_matrix(
    leaf_matrix: np.ndarray, topology: Dict[str, Any]
) -> np.ndarray:
    """
    Converts per-sample LightGBM pred_leaf indices of shape (N, T) with local per-tree
    leaf IDs into flattened global coordinates of shape (N, T) in [0, L).
    Validates exact shape and per-tree leaf bounds.
    """
    lm = np.asarray(leaf_matrix)
    if lm.ndim == 1:
        lm = lm[:, None]
    num_trees = int(topology["num_trees"])
    if lm.ndim != 2 or lm.shape[1] != num_trees:
        raise ValueError(f"Expected leaf_matrix shape (N, {num_trees}), got {lm.shape}.")
    if not np.issubdtype(lm.dtype, np.integer):
        raise ValueError(f"leaf_matrix must have integer dtype, got {lm.dtype}.")

    leaf_counts = topology["leaf_counts"]
    offsets = np.asarray(topology["tree_offsets"], dtype=np.int64)
    for t_idx, n_l in enumerate(leaf_counts):
        col = lm[:, t_idx]
        if len(col) > 0 and (np.any(col < 0) or np.any(col >= n_l)):
            bad_min = int(col.min())
            bad_max = int(col.max())
            raise ValueError(
                f"Tree {t_idx} leaf routing index out of bounds [0, {n_l}): min={bad_min}, max={bad_max}."
            )
    return lm.astype(np.int64, copy=False) + offsets[None, :]


def extract_stacked_leaf_values(model_or_booster: Any) -> np.ndarray:
    """
    Reads current leaf output values in canonical flattened ensemble order [0, L)
    using LightGBM's native Booster.get_leaf_output(tree_id, leaf_id) API.
    """
    booster = extract_booster(model_or_booster)
    topo = inspect_ensemble_topology(booster)
    vals = np.empty(topo["total_leaves"], dtype=np.float64)
    idx = 0
    for t_idx, n_l in enumerate(topo["leaf_counts"]):
        for l_idx in range(n_l):
            vals[idx] = float(booster.get_leaf_output(t_idx, l_idx))
            idx += 1
    return vals


def _extract_topology_signature_from_model_str(model_str: str) -> Dict[str, Any]:
    """Extracts immutable header, categorical footer, and per-tree split topology metadata."""
    normalized = model_str.replace("\r\n", "\n")
    lines = normalized.split("\n")

    header_meta: Dict[str, str] = {}
    pandas_cat_lines: List[str] = []
    trees: List[Dict[str, str]] = []
    current_tree: Optional[Dict[str, str]] = None
    in_trees = False

    structural_keys = {
        "num_leaves",
        "num_cat",
        "split_feature",
        "threshold",
        "decision_type",
        "left_child",
        "right_child",
        "cat_boundaries",
        "cat_threshold",
        "is_linear",
        "shrinkage",
    }

    for line in lines:
        s = line.strip()
        if s.startswith("Tree="):
            in_trees = True
            if current_tree is not None:
                trees.append(current_tree)
            current_tree = {"Tree": s.split("=", 1)[1].strip()}
            continue
        if s == "end of trees":
            if current_tree is not None:
                trees.append(current_tree)
                current_tree = None
            in_trees = False
            continue
        if s.startswith("pandas_categorical:"):
            pandas_cat_lines.append(s)
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            k_s = k.strip()
            v_s = v.strip()
            if not in_trees and k_s in {"version", "num_class", "num_tree_per_iteration", "label_index", "max_feature_idx", "objective", "feature_names"}:
                header_meta[k_s] = v_s
            elif in_trees and current_tree is not None and k_s in structural_keys:
                current_tree[k_s] = v_s

    return {
        "header": header_meta,
        "pandas_categorical": pandas_cat_lines,
        "trees": trees,
    }


def verify_booster_topology_invariance(
    reference_model: Any, candidate_model: Any
) -> Tuple[bool, List[str]]:
    """
    Verifies that candidate_model preserves the exact header metadata, feature order,
    pandas_categorical encoding, tree count, leaf counts, and all split/child/threshold
    topology of reference_model.
    """
    ref_b = extract_booster(reference_model)
    cand_b = extract_booster(candidate_model)

    mismatches: List[str] = []
    if ref_b.num_trees() != cand_b.num_trees():
        mismatches.append(f"Tree count mismatch: ref={ref_b.num_trees()}, cand={cand_b.num_trees()}")
    if ref_b.feature_name() != cand_b.feature_name():
        mismatches.append("Feature name ordering mismatch.")

    ref_sig = _extract_topology_signature_from_model_str(ref_b.model_to_string())
    cand_sig = _extract_topology_signature_from_model_str(cand_b.model_to_string())

    if ref_sig["header"] != cand_sig["header"]:
        mismatches.append(f"Header mismatch: ref={ref_sig['header']}, cand={cand_sig['header']}")
    if ref_sig["pandas_categorical"] != cand_sig["pandas_categorical"]:
        mismatches.append("Footer pandas_categorical mismatch.")

    if len(ref_sig["trees"]) != len(cand_sig["trees"]):
        mismatches.append(
            f"Parsed tree count mismatch: ref={len(ref_sig['trees'])}, cand={len(cand_sig['trees'])}"
        )
    else:
        for t_idx, (r_tree, c_tree) in enumerate(zip(ref_sig["trees"], cand_sig["trees"])):
            if r_tree != c_tree:
                diff_keys = sorted(
                    k for k in (set(r_tree.keys()) | set(c_tree.keys())) if r_tree.get(k) != c_tree.get(k)
                )
                mismatches.append(f"Tree {t_idx} structural mismatch on keys: {diff_keys}")

    return len(mismatches) == 0, mismatches


def compute_booster_topology_fingerprint(model_or_booster: Any) -> str:
    """
    Computes a deterministic SHA-256 fingerprint of the full immutable LightGBM
    ensemble structure: tree count, per-tree leaf counts & offsets, feature ordering,
    categorical metadata, and every tree's split features, thresholds, decision types,
    child pointers, categorical split boundaries/thresholds, and shrinkage.

    Unlike dimension-only hashes, any change to split thresholds, feature order, or
    categorical encodings produces a distinct topology fingerprint while remaining
    invariant under leaf-value updates across federated rounds.
    """
    if isinstance(model_or_booster, str):
        model_str = model_or_booster
        topo = inspect_ensemble_topology(model_str)
        sig = _extract_topology_signature_from_model_str(model_str)
        raw_fn = sig["header"].get("feature_names", "")
        feature_names = raw_fn.split(" ") if raw_fn else []
    else:
        booster = extract_booster(model_or_booster)
        model_str = booster.model_to_string()
        topo = inspect_ensemble_topology(booster)
        sig = _extract_topology_signature_from_model_str(model_str)
        feature_names = list(booster.feature_name())

    canonical_struct = {
        "schema": "npa-topology-v2",
        "num_trees": int(topo["num_trees"]),
        "total_leaves": int(topo["total_leaves"]),
        "leaf_counts": [int(x) for x in topo["leaf_counts"]],
        "tree_offsets": [int(x) for x in topo["tree_offsets"]],
        "feature_names": feature_names,
        "header": sig["header"],
        "pandas_categorical": sig["pandas_categorical"],
        "trees": sig["trees"],
    }
    encoded = json.dumps(canonical_struct, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_model_version(model_or_booster: Any) -> str:
    """
    Computes a deterministic SHA-256 digest of the complete incoming global model state,
    combining the full structural topology_fingerprint with exact IEEE-754 little-endian
    float64 leaf output values across all trees in canonical stacked order.

    Stable across canonical .txt / .joblib serialization and reload; strictly changes
    whenever any leaf weight or structural parameter changes.
    """
    import lightgbm as lgb

    if isinstance(model_or_booster, str):
        booster = lgb.Booster(model_str=model_or_booster)
    else:
        booster = extract_booster(model_or_booster)

    topo_fp = compute_booster_topology_fingerprint(booster)
    leaf_values = extract_stacked_leaf_values(booster)
    leaf_bytes = np.ascontiguousarray(leaf_values, dtype="<f8").tobytes()
    leaf_bytes_sha256 = hashlib.sha256(leaf_bytes).hexdigest()

    canonical_state = {
        "schema": "npa-model-version-v2",
        "topology_fingerprint": topo_fp,
        "total_leaves": int(len(leaf_values)),
        "leaf_values_sha256": leaf_bytes_sha256,
    }
    encoded = json.dumps(canonical_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def apply_leaf_delta_to_booster_copy(
    model_or_booster: Any,
    delta_v: np.ndarray,
    topology: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Applies a stacked global leaf update delta_v (shape=(L,)) to a deep serialized copy
    of the incoming Booster using LightGBM's supported C++ Booster.set_leaf_output() API.
    The original model_or_booster is never mutated in-place.

    Returns:
        updated_booster: New lgb.Booster with canonical round-tripped leaf outputs.
        audit_info: Exact before/after leaf values, adjustment magnitudes, and topology checks.
    """
    import lightgbm as lgb

    ref_booster = extract_booster(model_or_booster)
    inferred_topo = inspect_ensemble_topology(ref_booster)
    if topology is not None and topology != inferred_topo:
        raise ValueError("Provided topology metadata does not match the model's actual topology.")
    topo = inferred_topo

    dv = np.asarray(delta_v)
    if dv.dtype == np.bool_ or not np.issubdtype(dv.dtype, np.number):
        raise ValueError(f"delta_v must be numeric, got dtype {dv.dtype}.")
    dv = dv.astype(np.float64, copy=False)
    total_leaves = int(topo["total_leaves"])
    if dv.ndim != 1 or len(dv) != total_leaves:
        raise ValueError(f"Expected 1D delta_v of length {total_leaves}, got shape {dv.shape}.")
    if not np.all(np.isfinite(dv)):
        raise ValueError("delta_v contains NaN or infinite values.")

    old_leaf_values = extract_stacked_leaf_values(ref_booster)
    booster_copy = lgb.Booster(model_str=ref_booster.model_to_string())

    flat_idx = 0
    for t_idx, n_l in enumerate(topo["leaf_counts"]):
        for l_idx in range(n_l):
            new_val = float(old_leaf_values[flat_idx] + dv[flat_idx])
            booster_copy.set_leaf_output(t_idx, l_idx, new_val)
            flat_idx += 1

    # Round-trip through model_to_string() so saved text/binary serialization reflects updates identically
    canonical_str = booster_copy.model_to_string()
    reloaded_booster = lgb.Booster(model_str=canonical_str)

    topo_ok, topo_errs = verify_booster_topology_invariance(ref_booster, reloaded_booster)
    if not topo_ok:
        raise RuntimeError(f"Topology invariance check failed after leaf update: {topo_errs}")

    new_leaf_values = extract_stacked_leaf_values(reloaded_booster)
    actual_deltas = new_leaf_values - old_leaf_values
    max_update_err = float(np.max(np.abs(actual_deltas - dv))) if total_leaves > 0 else 0.0
    if max_update_err > 1e-10:
        raise RuntimeError(
            f"Applied leaf delta discrepancy exceeded tolerance: max_err={max_update_err:.3e}"
        )

    audit_info = {
        "num_trees": int(topo["num_trees"]),
        "total_leaves": total_leaves,
        "max_abs_delta_v": float(np.max(np.abs(dv))) if total_leaves > 0 else 0.0,
        "mean_abs_delta_v": float(np.mean(np.abs(dv))) if total_leaves > 0 else 0.0,
        "nonzero_updated_leaves": int(np.sum(np.abs(dv) > 0.0)),
        "max_leaf_roundtrip_error": max_update_err,
        "topology_invariant": True,
    }
    return reloaded_booster, audit_info


class NPABoosterWrapper:
    """
    Lightweight scikit-learn-compatible wrapper around an experimental LightGBM Booster
    providing .booster_, .predict_proba(), and .predict() using canonical model_str state.
    """

    def __init__(self, booster_model_str: str, threshold: float = 0.5):
        import lightgbm as lgb

        self.booster_model_str = booster_model_str
        self.threshold = float(threshold)
        self._booster = lgb.Booster(model_str=booster_model_str)

    @property
    def booster_(self) -> Any:
        return self._booster

    def __getstate__(self) -> Dict[str, Any]:
        return {"booster_model_str": self.booster_model_str, "threshold": self.threshold}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        import lightgbm as lgb

        self.booster_model_str = state["booster_model_str"]
        self.threshold = float(state.get("threshold", 0.5))
        self._booster = lgb.Booster(model_str=self.booster_model_str)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_scores = np.asarray(self._booster.predict(X, raw_score=True), dtype=np.float64)
        probs_pos = np.empty_like(raw_scores, dtype=np.float64)
        pos_mask = raw_scores >= 0.0
        probs_pos[pos_mask] = 1.0 / (1.0 + np.exp(-raw_scores[pos_mask]))
        exp_z = np.exp(raw_scores[~pos_mask])
        probs_pos[~pos_mask] = exp_z / (1.0 + exp_z)
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X: Any) -> np.ndarray:
        probs_pos = self.predict_proba(X)[:, 1]
        return (probs_pos >= self.threshold).astype(np.int64)

