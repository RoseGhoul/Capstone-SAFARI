"""
Master Runner: Complete End-to-End APP-FL Simulation
====================================================
100% In-Memory & Safe Dry-Run (Zero Disk/Database Mutations).

Executes Stages 1 through 4 in sequence:
  1. Inspect Baseline Model (APP_B_v1, 4 trees, 39 features)
  2. Single-Bank Local Training & Privacy Payload Inspection (client_1)
  3. Multi-Bank Federation & Server FedGBDT-Hybrid Aggregation (client_1, 2, 3 -> 10 trees)
  4. Candidate Validation Gate, Threshold Calibration & Registry Governance
"""

import importlib
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Dynamically import numbered simulation modules
s01 = importlib.import_module("app_fl.simulations.01_inspect_baseline")
s02 = importlib.import_module("app_fl.simulations.02_single_bank_train")
s03 = importlib.import_module("app_fl.simulations.03_multibank_aggregation")
s04 = importlib.import_module("app_fl.simulations.04_candidate_validation_gate")

run_inspect_baseline = s01.run_inspect_baseline
run_single_bank_train = s02.run_single_bank_train
run_multibank_aggregation = s03.run_multibank_aggregation
run_candidate_validation_gate = s04.run_candidate_validation_gate


def run_all() -> None:
    t_start = time.perf_counter()
    print("#" * 76)
    print("  SAFARI APP FEDERATED LEARNING (FedGBDT-Hybrid) COMPLETE SIMULATION")
    print("#" * 76)
    print("Mode: SAFE / IN-MEMORY EXECUTION (No files or databases modified)\n")

    # Stage 1
    run_inspect_baseline()

    # Stage 2
    run_single_bank_train(client_id="client_1")

    # Stage 3
    base_booster, candidate_booster = run_multibank_aggregation()

    # Stage 4: Directly evaluates the in-memory candidate produced in Stage 3
    gate_result = run_candidate_validation_gate(
        candidate_booster=candidate_booster,
        candidate_version_label="In-Memory Candidate (Stage 3 Aggregation Output)",
    )

    elapsed = time.perf_counter() - t_start
    print("#" * 76)
    print(f"  COMPLETE FEDERATED SIMULATION FINISHED SUCCESSFULLY in {elapsed:.2f}s")
    print("#" * 76)
    print("Key Takeaways:")
    print("  * Shared Topology: 4 baseline trees refitted by all 3 banks.")
    print("  * Residual Trees: 2 trees grown locally by each bank (6 total).")
    print("  * Aggregation: Hessian-weighted leaf refit + sample-weighted residuals -> 10 trees.")
    print("  * Privacy: ~21.5 KB serialized LightGBM tree strings exchanged (raw transactions omitted).")

    if isinstance(gate_result, dict) and "strict_01_threshold" in gate_result:
        th_val = gate_result["strict_01_threshold"]
        gate_status = "PASSED" if gate_result.get("passed") else "FAILED"
        print(f"  * Validation Gate: {gate_status} on disjoint holdout split with calibrated threshold {th_val:.6f}.")
    else:
        print("  * Validation Gate: Status unavailable (missing or invalid validation result).")
    print("#" * 76)
    print()


if __name__ == "__main__":
    run_all()
