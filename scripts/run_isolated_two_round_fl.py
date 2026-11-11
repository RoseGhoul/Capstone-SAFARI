import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app_fl.common.config import APP_MODEL_B_FEATURES
from app_fl.orchestrator import APPFederatedOrchestrator
from app_fl.server.model_registry import APPModelRegistry


def get_file_hash(path: str) -> str:
    if not os.path.exists(path):
        return "NON_EXISTENT"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def get_booster_hash(booster) -> str:
    return hashlib.sha256(booster.model_to_string().encode("utf-8")).hexdigest().upper()


def list_directory_tree(root_dir: str) -> List[str]:
    records = []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, root_dir)
            size = os.path.getsize(full_path)
            records.append(f"{rel_path} ({size:,} bytes)")
    return sorted(records)


def main():
    print("=" * 80)
    print(" SAFARI APP FL: ISOLATED TWO-ROUND FLOWER EXPERIMENT")
    print("=" * 80)

    # 1. Record pre-execution real state hashes
    real_registry_index = os.path.join(PROJECT_ROOT, "models", "app", "registry_index.json")
    real_db_paths = {
        "client_1": os.path.join(PROJECT_ROOT, "app_fl", "sites_data", "client_1", "feedback.db"),
        "client_2": os.path.join(PROJECT_ROOT, "app_fl", "sites_data", "client_2", "feedback.db"),
        "client_3": os.path.join(PROJECT_ROOT, "app_fl", "sites_data", "client_3", "feedback.db"),
    }
    real_docs_report = os.path.join(PROJECT_ROOT, "docs", "APP_FL_EVALUATION_REPORT.md")

    pre_hashes = {
        "registry_index": get_file_hash(real_registry_index),
        "feedback_dbs": {sid: get_file_hash(p) for sid, p in real_db_paths.items()},
        "docs_report": get_file_hash(real_docs_report),
    }

    print("\n[Step 1] Pre-Execution Integrity Baseline:")
    print(f"  Real registry index: {pre_hashes['registry_index']}")
    for sid, h in pre_hashes["feedback_dbs"].items():
        print(f"  Real {sid} feedback.db: {h}")
    print(f"  Real docs report: {pre_hashes['docs_report']}")

    # 2. Create Temporary Sandbox Root
    sandbox_root = tempfile.mkdtemp(prefix="safari_app_fl_sandbox_")
    sandbox_models_root = os.path.join(sandbox_root, "models")
    sandbox_sites_dir = os.path.join(sandbox_root, "sites_data")
    sandbox_report_path = os.path.join(sandbox_root, "docs", "APP_FL_EVALUATION_REPORT.md")

    print("\n[Step 2] Sandbox Environment Created:")
    print(f"  Sandbox root: {sandbox_root}")
    print(f"  Sandbox models root: {sandbox_models_root}")
    print(f"  Sandbox sites data dir: {sandbox_sites_dir}")
    print(f"  Sandbox report output: {sandbox_report_path}")

    # Copy real feedback DBs into sandbox sites directory
    for sid, src_p in real_db_paths.items():
        dest_dir = os.path.join(sandbox_sites_dir, sid)
        os.makedirs(dest_dir, exist_ok=True)
        dest_p = os.path.join(dest_dir, "feedback.db")
        shutil.copy2(src_p, dest_p)
        print(f"  Copied {sid} feedback.db -> {dest_p} (Hash: {get_file_hash(dest_p)})")

    # 3. Initialize Sandbox Model Registry & Verify Baseline
    sandbox_registry = APPModelRegistry(models_root=sandbox_models_root)
    base_booster, base_meta = sandbox_registry.load_booster("APP_B_v1")
    base_hash = get_booster_hash(base_booster)
    base_trees = int(base_booster.num_trees())
    base_features = base_booster.feature_name()

    print("\n[Step 3] Baseline Verification in Sandbox Registry:")
    print(f"  Model Version: {base_meta['model_version']}")
    print(f"  Booster SHA-256 Hash: {base_hash}")
    print(f"  Tree Count: {base_trees}")
    print(f"  Feature Count: {len(base_features)} (Expected: 39)")
    assert base_meta["model_version"] == "APP_B_v1", f"Unexpected version: {base_meta['model_version']}"
    assert base_trees == 4, f"Expected 4 trees, got {base_trees}"
    assert len(base_features) == 39, f"Expected 39 features, got {len(base_features)}"
    assert base_features == APP_MODEL_B_FEATURES, "Feature names do not match APP_MODEL_B_FEATURES schema!"
    print("  Baseline schema, tree count, and features verified 100% OK.")

    # 4. Instantiate APPFederatedOrchestrator with full sandbox redirection
    orchestrator = APPFederatedOrchestrator(
        registry=sandbox_registry,
        sites_data_dir=sandbox_sites_dir,
        report_output_path=sandbox_report_path,
        min_clients=3,
        max_clients=3,
        local_trees_per_round=2,
        validation_required=True,
        auto_deploy=False,
    )

    print("\n[Step 4] Starting Genuine Two-Round Flower Execution...")
    start_time = time.perf_counter()

    experiment_report = orchestrator.run_federated_pipeline(
        num_rounds=2,
        force_rebuild_partitions=False,
        seed_feedback=False,
        starting_version=None,
    )
    total_sec = time.perf_counter() - start_time
    print(f"\n[Step 5] Flower Pipeline Finished in {total_sec:.2f}s.")

    fl_exec = experiment_report["fl_execution"]
    round_history = fl_exec["round_history"]

    print("\n" + "=" * 80)
    print(" FLOWER MULTI-ROUND TELEMETRY & PARENT-MODEL INTEGRITY AUDIT")
    print("=" * 80)

    # Detailed inspection of Round 1
    r1 = round_history[0]
    r1_cand_v = r1["candidate_version"]
    r1_accepted = r1["accepted"]
    r1_cand_booster, r1_cand_meta = sandbox_registry.load_booster(r1_cand_v)
    r1_cand_hash = get_booster_hash(r1_cand_booster)
    r1_cand_trees = int(r1_cand_booster.num_trees())
    r1_base_trees = r1["aggregation_meta"]["base_trees_count"]
    r1_parent = r1_cand_meta["parent_model_version"]
    r1_val_rep = r1["validation_report"]
    r1_cand_metrics = r1_val_rep["candidate_val_metrics"]
    r1_cal_th = r1_val_rep["candidate_thresholds"]

    print(f"\n--- ROUND 1 (Server Round 1) ---")
    print(f"  Parent Model Version: {r1_parent}")
    print(f"  Parent Base Trees: {r1_base_trees}")
    print(f"  Participating Clients: {r1['client_count']} ([client_1, client_2, client_3])")
    print(f"  Total Training Samples: {r1['total_train_samples']:,} ({r1['total_train_positives']:,} frauds)")
    print(f"  Candidate Version Allocated: {r1_cand_v}")
    print(f"  Candidate Trees: {r1_cand_trees} (Base: {r1_base_trees} + Residuals: {r1['aggregation_meta']['residual_trees_collected']})")
    print(f"  Candidate Booster SHA-256: {r1_cand_hash}")
    print(f"  Validation Gate Decision: {'PASSED (Accepted)' if r1_accepted else 'REJECTED'}")
    print(f"  Gate Metrics:")
    print(f"    ROC-AUC: {r1_cand_metrics['roc_auc']:.6f}")
    print(f"    PR-AUC:  {r1_cand_metrics['pr_auc']:.6f}")
    print(f"    Recall @ 0.1% FPR:    {r1_cand_metrics['at_01_fpr']['recall']*100:.2f}%")
    print(f"    Precision @ 0.1% FPR: {r1_cand_metrics['at_01_fpr']['precision']*100:.2f}%")
    print(f"    Actual FPR @ 0.1%:    {r1_cand_metrics['at_01_fpr']['fpr']*100:.4f}%")
    print(f"  Calibrated Strict Threshold (0.1% FPR): {r1_cal_th['strict_01_fpr']:.6f}")
    print(f"  Active Version After Round 1: {r1['active_version_after_round']}")

    # Detailed inspection of Round 2
    r2 = round_history[1]
    r2_cand_v = r2["candidate_version"]
    r2_accepted = r2["accepted"]
    r2_cand_booster, r2_cand_meta = sandbox_registry.load_booster(r2_cand_v)
    r2_cand_hash = get_booster_hash(r2_cand_booster)
    r2_cand_trees = int(r2_cand_booster.num_trees())
    r2_base_trees = r2["aggregation_meta"]["base_trees_count"]
    r2_parent = r2_cand_meta["parent_model_version"]
    r2_val_rep = r2["validation_report"]
    r2_cand_metrics = r2_val_rep["candidate_val_metrics"]
    r2_cal_th = r2_val_rep["candidate_thresholds"]

    print(f"\n--- ROUND 2 (Server Round 2) ---")
    print(f"  Parent Model Version: {r2_parent}")
    print(f"  Parent Base Trees: {r2_base_trees}")
    print(f"  Participating Clients: {r2['client_count']} ([client_1, client_2, client_3])")
    print(f"  Total Training Samples: {r2['total_train_samples']:,} ({r2['total_train_positives']:,} frauds)")
    print(f"  Candidate Version Allocated: {r2_cand_v}")
    print(f"  Candidate Trees: {r2_cand_trees} (Base: {r2_base_trees} + Residuals: {r2['aggregation_meta']['residual_trees_collected']})")
    print(f"  Candidate Booster SHA-256: {r2_cand_hash}")
    print(f"  Validation Gate Decision: {'PASSED (Accepted)' if r2_accepted else 'REJECTED'}")
    print(f"  Gate Metrics:")
    print(f"    ROC-AUC: {r2_cand_metrics['roc_auc']:.6f}")
    print(f"    PR-AUC:  {r2_cand_metrics['pr_auc']:.6f}")
    print(f"    Recall @ 0.1% FPR:    {r2_cand_metrics['at_01_fpr']['recall']*100:.2f}%")
    print(f"    Precision @ 0.1% FPR: {r2_cand_metrics['at_01_fpr']['precision']*100:.2f}%")
    print(f"    Actual FPR @ 0.1%:    {r2_cand_metrics['at_01_fpr']['fpr']*100:.4f}%")
    print(f"  Calibrated Strict Threshold (0.1% FPR): {r2_cal_th['strict_01_fpr']:.6f}")
    print(f"  Active Version After Round 2: {r2['active_version_after_round']}")

    # Mathematical Proof of Parent Booster Continuity
    print("\n" + "=" * 80)
    print(" VERIFICATION: CROSS-ROUND PARENT BOOSTER CONTINUITY")
    print("=" * 80)
    if r1_accepted:
        print(f"  [PROOF 1] Round 1 candidate ({r1_cand_v}) was ACCEPTED by the validation gate.")
        print(f"  [PROOF 2] Round 2 registered parent version is '{r2_parent}' == '{r1_cand_v}': {r2_parent == r1_cand_v}")
        print(f"  [PROOF 3] Round 1 output trees ({r1_cand_trees}) == Round 2 base trees ({r2_base_trees}): {r1_cand_trees == r2_base_trees}")
        print(f"  [PROOF 4] Round 2 grew from {r2_base_trees} base trees -> {r2_cand_trees} candidate trees.")
        assert r2_parent == r1_cand_v, f"Expected Round 2 parent to be {r1_cand_v}, got {r2_parent}"
        assert r2_base_trees == r1_cand_trees, f"Expected Round 2 base trees to match Round 1 output trees ({r1_cand_trees}), got {r2_base_trees}"
        print("  -> PROVEN: Round 2 received and started from the accepted Round 1 candidate booster!")
    else:
        print(f"  [PROOF 1] Round 1 candidate ({r1_cand_v}) was REJECTED by the validation gate.")
        print(f"  [PROOF 2] Round 2 retained prior accepted parent '{r2_parent}' == '{r1_parent}': {r2_parent == r1_parent}")
        print(f"  [PROOF 3] Round 2 base trees remained {r2_base_trees} == {r1_base_trees}: {r2_base_trees == r1_base_trees}")
        assert r2_parent == r1_parent, f"Expected Round 2 parent to retain prior parent {r1_parent}, got {r2_parent}"
        print("  -> PROVEN: Round 2 retained the accepted prior parent booster!")

    # 5. Untouched Final Test Set Comparison (from orchestrator report)
    test_comp = experiment_report["untouched_test_split_comparison"]
    print("\n" + "=" * 80)
    print(" UNTOUCHED FINAL TEST SET EVALUATION (step > 650, 80,826 rows)")
    print("=" * 80)
    b_test = test_comp["baseline_APP_B_v1"]
    f_test = test_comp["federated_calibrated_thresholds"]
    print(f"  Metric                      | Baseline (APP_B_v1) | Final Federated ({experiment_report['federated_version']})")
    print(f"  ----------------------------+---------------------+----------------------------")
    print(f"  ROC-AUC                     | {b_test['roc_auc']:.6f}            | {f_test['roc_auc']:.6f}")
    print(f"  PR-AUC                      | {b_test['pr_auc']:.6f}            | {f_test['pr_auc']:.6f}")
    print(f"  Recall @ 0.1% FPR           | {b_test['at_01_fpr']['recall']*100:.2f}%               | {f_test['at_01_fpr']['recall']*100:.2f}%")
    print(f"  Precision @ 0.1% FPR        | {b_test['at_01_fpr']['precision']*100:.2f}%               | {f_test['at_01_fpr']['precision']*100:.2f}%")
    print(f"  Actual FPR @ 0.1% Target    | {b_test['at_01_fpr']['fpr']*100:.4f}%              | {f_test['at_01_fpr']['fpr']*100:.4f}%")
    print(f"  F1-Score @ 0.1% FPR         | {b_test['at_01_fpr']['f1']:.4f}              | {f_test['at_01_fpr']['f1']:.4f}")

    # 6. Inventory of Files Written in Sandbox
    sandbox_files = list_directory_tree(sandbox_root)
    print("\n" + "=" * 80)
    print(f" SANDBOX FILES CREATED ({len(sandbox_files)} files total)")
    print("=" * 80)
    for f in sandbox_files:
        print(f"  {f}")

    # 7. Post-Execution Real State Integrity Verification
    post_hashes = {
        "registry_index": get_file_hash(real_registry_index),
        "feedback_dbs": {sid: get_file_hash(p) for sid, p in real_db_paths.items()},
        "docs_report": get_file_hash(real_docs_report),
    }

    print("\n" + "=" * 80)
    print(" POST-EXECUTION IMMUTABILITY VERIFICATION")
    print("=" * 80)
    print(f"  Real registry index SHA-256:")
    print(f"    Before: {pre_hashes['registry_index']}")
    print(f"    After:  {post_hashes['registry_index']}")
    print(f"    Match:  {pre_hashes['registry_index'] == post_hashes['registry_index']}")
    assert pre_hashes["registry_index"] == post_hashes["registry_index"], "FATAL: Real registry index changed!"

    for sid in ["client_1", "client_2", "client_3"]:
        h_before = pre_hashes["feedback_dbs"][sid]
        h_after = post_hashes["feedback_dbs"][sid]
        print(f"  Real {sid} feedback.db SHA-256:")
        print(f"    Before: {h_before}")
        print(f"    After:  {h_after}")
        print(f"    Match:  {h_before == h_after}")
        assert h_before == h_after, f"FATAL: Real {sid} feedback database was mutated!"

    print(f"  Real docs report SHA-256:")
    print(f"    Before: {pre_hashes['docs_report']}")
    print(f"    After:  {post_hashes['docs_report']}")
    print(f"    Match:  {pre_hashes['docs_report'] == post_hashes['docs_report']}")
    assert pre_hashes["docs_report"] == post_hashes["docs_report"], "FATAL: Real docs report changed!"

    print("\n  ALL INTEGRITY SAFEGUARDS VERIFIED: Zero production mutations detected.")

    # Clean up sandbox only after recording everything
    print(f"\nCleaning up sandbox directory at {sandbox_root}...")
    shutil.rmtree(sandbox_root, ignore_errors=True)
    print("Sandbox successfully cleaned up.")
    print("\nEXPERIMENT RUN COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
