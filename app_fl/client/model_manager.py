import os
import pickle
import re
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np

from app_fl.common.config import BASELINE_PKL_PATH, BASELINE_TXT_PATH


class BoosterWrapperClassifier:
    """
    Scikit-learn compatible wrapper around a LightGBM Booster so that any
    federated global Booster can be saved as a .pkl and loaded seamlessly by
    existing inference services expecting .predict_proba(X) and .predict(X).
    """

    def __init__(self, booster_model_str: str, threshold: float = 0.998786):
        self.booster_model_str = booster_model_str
        self.threshold = threshold
        self._booster = lgb.Booster(model_str=booster_model_str)

    @property
    def booster_(self) -> lgb.Booster:
        return self._booster

    def __getstate__(self) -> Dict[str, Any]:
        return {"booster_model_str": self.booster_model_str, "threshold": self.threshold}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.booster_model_str = state["booster_model_str"]
        self.threshold = state.get("threshold", 0.998786)
        self._booster = lgb.Booster(model_str=self.booster_model_str)

    def predict_proba(self, X: Any) -> np.ndarray:
        probs_pos = np.asarray(self._booster.predict(X), dtype=np.float64)
        probs_neg = 1.0 - probs_pos
        return np.column_stack([probs_neg, probs_pos])

    def predict(self, X: Any) -> np.ndarray:
        probs_pos = np.asarray(self._booster.predict(X), dtype=np.float64)
        return (probs_pos >= self.threshold).astype(np.int32)


def load_baseline_booster() -> lgb.Booster:
    """Loads the read-only baseline APP Model B Booster."""
    if os.path.exists(BASELINE_TXT_PATH):
        return lgb.Booster(model_file=BASELINE_TXT_PATH)
    if os.path.exists(BASELINE_PKL_PATH):
        with open(BASELINE_PKL_PATH, "rb") as f:
            model = pickle.load(f)
        return model.booster_
    raise FileNotFoundError("Baseline APP Model B artifacts not found!")


def booster_to_ndarray(booster: lgb.Booster) -> List[np.ndarray]:
    """Serializes a LightGBM Booster into a Flower-compatible list of uint8 NumPy arrays."""
    model_str = booster.model_to_string()
    encoded = np.frombuffer(model_str.encode("utf-8"), dtype=np.uint8).copy()
    return [encoded]


def ndarray_to_booster(ndarrays: List[np.ndarray]) -> lgb.Booster:
    """Deserializes a LightGBM Booster from a Flower list of uint8 NumPy arrays."""
    if not ndarrays or len(ndarrays) == 0:
        raise ValueError("Empty ndarray list received; cannot deserialize LightGBM Booster.")
    raw_bytes = ndarrays[0].tobytes()
    model_str = raw_bytes.decode("utf-8")
    return lgb.Booster(model_str=model_str)


def parse_lgbm_model_string(model_str: str) -> Dict[str, Any]:
    """
    Parses a LightGBM native Booster text string (v4) into its structural components:
    - header_lines: lines before Tree=0 (excluding tree_sizes)
    - trees: list of dicts, each with raw lines, leaf_value array, leaf_weight array, leaf_count array
    - footer_block: everything from 'end of trees' to the end
    """
    normalized = model_str.replace("\r\n", "\n")

    tree0_match = re.search(r"\nTree=0\n", normalized)
    end_trees_match = re.search(r"\nend of trees\n", normalized)
    if not tree0_match or not end_trees_match:
        raise ValueError("Invalid LightGBM model string: missing 'Tree=0' or 'end of trees' markers.")

    header_block = normalized[: tree0_match.start()].strip("\n")
    trees_block = normalized[tree0_match.start() + 1 : end_trees_match.start()]
    footer_block = normalized[end_trees_match.start() + 1 :]

    header_lines = [
        line for line in header_block.split("\n") if not line.startswith("tree_sizes=")
    ]

    raw_tree_chunks = re.split(r"(?=\nTree=\d+\n)", "\n" + trees_block.strip("\n"))
    trees = []
    for chunk in raw_tree_chunks:
        chunk_clean = chunk.strip("\n")
        if not chunk_clean:
            continue
        lines = chunk_clean.split("\n")
        leaf_val = None
        leaf_w = None
        leaf_c = None
        for line in lines:
            if line.startswith("leaf_value="):
                leaf_val = np.array([float(x) for x in line.split("=", 1)[1].strip().split()], dtype=np.float64)
            elif line.startswith("leaf_weight="):
                leaf_w = np.array([float(x) for x in line.split("=", 1)[1].strip().split()], dtype=np.float64)
            elif line.startswith("leaf_count="):
                leaf_c = np.array([int(float(x)) for x in line.split("=", 1)[1].strip().split()], dtype=np.int64)
        trees.append(
            {
                "lines": lines,
                "leaf_value": leaf_val,
                "leaf_weight": leaf_w,
                "leaf_count": leaf_c,
            }
        )

    return {
        "header_lines": header_lines,
        "trees": trees,
        "footer_block": footer_block,
    }


def update_tree_leaves(
    tree_dict: Dict[str, Any],
    new_leaf_value: np.ndarray,
    new_leaf_weight: Optional[np.ndarray] = None,
    new_leaf_count: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Returns a copy of a parsed tree dict with updated leaf_value, leaf_weight, and leaf_count lines."""
    updated_lines = []
    for line in tree_dict["lines"]:
        if line.startswith("leaf_value="):
            vals_str = " ".join(f"{v:.16g}" for v in new_leaf_value)
            updated_lines.append(f"leaf_value={vals_str}")
        elif line.startswith("leaf_weight=") and new_leaf_weight is not None:
            w_str = " ".join(f"{w:.16g}" for w in new_leaf_weight)
            updated_lines.append(f"leaf_weight={w_str}")
        elif line.startswith("leaf_count=") and new_leaf_count is not None:
            c_str = " ".join(str(int(round(c))) for c in new_leaf_count)
            updated_lines.append(f"leaf_count={c_str}")
        else:
            updated_lines.append(line)

    return {
        "lines": updated_lines,
        "leaf_value": new_leaf_value.copy(),
        "leaf_weight": new_leaf_weight.copy() if new_leaf_weight is not None else tree_dict["leaf_weight"],
        "leaf_count": new_leaf_count.copy() if new_leaf_count is not None else tree_dict["leaf_count"],
    }


def assemble_lgbm_booster(
    header_lines: List[str],
    trees: List[Dict[str, Any]],
    footer_block: str,
) -> Tuple[lgb.Booster, str]:
    """
    Re-indexes Tree=0..N-1, omits tree_sizes so LightGBM's parser reads trees
    sequentially without byte-offset drift, and then re-serializes via LightGBM's
    native C++ model_to_string() to produce a canonical Booster.
    """
    formatted_tree_blocks = []

    for idx, t in enumerate(trees):
        lines = list(t["lines"])
        if lines[0].startswith("Tree="):
            lines[0] = f"Tree={idx}"
        else:
            lines.insert(0, f"Tree={idx}")

        block_str = "\n".join(lines) + "\n\n"
        formatted_tree_blocks.append(block_str)

    assembled_str = (
        "\n".join(header_lines)
        + "\n\n"
        + "".join(formatted_tree_blocks)
        + footer_block.lstrip("\n")
    )

    booster = lgb.Booster(model_str=assembled_str)
    canonical_str = booster.model_to_string()
    return lgb.Booster(model_str=canonical_str), canonical_str


def save_booster_artifacts(
    booster: lgb.Booster,
    target_dir: str,
    threshold: float = 0.998786,
) -> Tuple[str, str]:
    """Saves both model.txt (native Booster) and model.pkl (Scikit-learn compatible wrapper) in target_dir."""
    os.makedirs(target_dir, exist_ok=True)
    txt_path = os.path.join(target_dir, "model.txt")
    pkl_path = os.path.join(target_dir, "model.pkl")

    model_str = booster.model_to_string()
    with open(txt_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(model_str)

    wrapper = BoosterWrapperClassifier(booster_model_str=model_str, threshold=threshold)
    with open(pkl_path, "wb") as f:
        pickle.dump(wrapper, f)

    return txt_path, pkl_path


def extract_tree_topology_signature(tree_dict: Dict[str, Any]) -> Dict[str, str]:
    """
    Extracts all structural/topology fields of a parsed LightGBM tree, excluding
    Tree index, shrinkage, leaf_value, leaf_weight, and leaf_count.
    Used to prove that leaf refitting and shared-tree aggregation never alter
    split_feature, threshold, decision_type, left_child, right_child, internal_value,
    internal_weight, internal_count, or categorical split metadata.
    """
    structural_keys = {
        "num_leaves",
        "num_cat",
        "split_feature",
        "split_gain",
        "threshold",
        "decision_type",
        "left_child",
        "right_child",
        "internal_value",
        "internal_weight",
        "internal_count",
        "cat_boundaries",
        "cat_threshold",
        "is_linear",
    }
    sig: Dict[str, str] = {}
    for line in tree_dict["lines"]:
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip() in structural_keys:
                sig[k.strip()] = v.strip()
    return sig


def verify_shared_tree_topology(
    reference_booster: lgb.Booster,
    candidate_booster: lgb.Booster,
    num_shared_trees: Optional[int] = None,
) -> Tuple[bool, List[str]]:
    """
    Programmatically verifies that the first num_shared_trees in candidate_booster
    have the exact same tree split topology, feature ordering, and categorical metadata
    as reference_booster.
    """
    ref_parsed = parse_lgbm_model_string(reference_booster.model_to_string())
    cand_parsed = parse_lgbm_model_string(candidate_booster.model_to_string())

    n_shared = num_shared_trees if num_shared_trees is not None else len(ref_parsed["trees"])
    mismatches: List[str] = []

    if len(cand_parsed["trees"]) < n_shared:
        mismatches.append(
            f"Candidate has fewer trees ({len(cand_parsed['trees'])}) than shared count ({n_shared})"
        )
        return False, mismatches

    # Verify feature names and categorical metadata in header/footer
    ref_header_dict = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in ref_parsed["header_lines"]
        if "=" in line and not line.startswith("num_class")
    }
    cand_header_dict = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in cand_parsed["header_lines"]
        if "=" in line and not line.startswith("num_class")
    }
    for key in ["max_feature_idx", "feature_names", "objective"]:
        if ref_header_dict.get(key) != cand_header_dict.get(key):
            mismatches.append(f"Header mismatch on {key}")

    # Check pandas_categorical in footer
    ref_cat = [l for l in ref_parsed["footer_block"].split("\n") if l.startswith("pandas_categorical:")]
    cand_cat = [l for l in cand_parsed["footer_block"].split("\n") if l.startswith("pandas_categorical:")]
    if ref_cat != cand_cat:
        mismatches.append("Footer pandas_categorical mismatch")

    # Check shared tree topologies
    for t_idx in range(n_shared):
        ref_sig = extract_tree_topology_signature(ref_parsed["trees"][t_idx])
        cand_sig = extract_tree_topology_signature(cand_parsed["trees"][t_idx])
        if ref_sig != cand_sig:
            for k in set(ref_sig.keys()) | set(cand_sig.keys()):
                if ref_sig.get(k) != cand_sig.get(k):
                    mismatches.append(f"Tree {t_idx} topology mismatch on '{k}'")

    return len(mismatches) == 0, mismatches

