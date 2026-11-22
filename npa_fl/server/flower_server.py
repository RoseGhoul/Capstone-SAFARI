"""
SAFARI — NPA Phase C2.3 Flower ServerApp & Validation Data Loader.

ARCHITECTURAL ISOLATION GUARANTEE:
This module loads ONLY the authorized reference LightGBM model (or accepted
checkpoint) and server validation dataset (X_val.joblib, y_val.npy). It never
imports BankLocalDatasetStore or reads client training files (X_client_*.joblib,
y_client_*.npy, or X_pool).
"""

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from npa_fl.client.local_trainer import validate_binary_targets
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    PHASE_B_VAL_COUNT,
)
from npa_fl.common.feature_contract import validate_feature_matrix
from npa_fl.common.leaf_interface import extract_booster
from npa_fl.server.strategy import NPAServerConfig, NPASufficientStatsStrategy


def load_reference_booster(model_name: str, models_dir: Path | str = C2_1_MODELS_DIR) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """Loads one of the frozen C2.1 reference models and computes its artifact SHA-256."""
    mpath = Path(models_dir) / f"{model_name}.joblib"
    if not mpath.exists():
        raise FileNotFoundError(f"Reference model not found at '{mpath}'.")
    raw_sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    booster = extract_booster(joblib.load(mpath))
    snapshot = lgb.Booster(model_str=booster.model_to_string())
    return snapshot, {"reference_model_path": str(mpath), "reference_model_sha256": raw_sha}


def load_server_validation_data(
    results_dir: Path | str = C2_1_RESULTS_DIR,
    expected_count: Optional[int] = PHASE_B_VAL_COUNT,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Loads and validates ONLY the authorized server validation split (X_val, y_val)."""
    rdir = Path(results_dir)
    x_path = rdir / "X_val.joblib"
    y_path = rdir / "y_val.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Server validation artifacts missing: {x_path} / {y_path}.")
    X_val = joblib.load(x_path)
    y_val = np.load(y_path)

    ok_x, errs = validate_feature_matrix(X_val, strict_order=True, allow_extra_columns=False)
    if not ok_x:
        raise ValueError(f"Server validation feature validation failed: {errs}")
    y_vec = validate_binary_targets(y_val, expected_len=len(X_val))
    if expected_count is not None and len(X_val) != int(expected_count):
        raise ValueError(
            f"Server validation count mismatch: got {len(X_val)}, expected {expected_count}."
        )
    return X_val, y_vec


def create_npa_server_app(
    strategy: NPASufficientStatsStrategy,
    output_holder: Dict[str, Any],
) -> ServerApp:
    """Wraps NPASufficientStatsStrategy inside an official Flower 1.39 ServerApp."""
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        summary = strategy.run(grid)
        output_holder["run_summary"] = summary
        output_holder["final_booster_str"] = strategy.current_booster.model_to_string()

    return app
