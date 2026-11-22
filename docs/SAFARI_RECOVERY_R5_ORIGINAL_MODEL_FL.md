# SAFARI Recovery Phase R5 — Migration Notice (Superseded by Original FedGBDT-Hybrid Restoration)

> **Status: SUPERSEDED & REMOVED FROM ACTIVE ARCHITECTURE**

The earlier Recovery Phase R5 record-level DP fixed-topology leaf-refitting implementation (`serving/fl_r5/`, `serving/simulation_data/r5_fl_sandbox/`, candidate `APP_FL_R5_v1`, `tests/test_r5_original_model_fl.py`, and `docs/SAFARI_RECOVERY_R6_R5_METRIC_RECONCILIATION.md`) has been **retired and removed from the active SAFARI project**.

The project owner confirmed that **FedGBDT-Hybrid** (Hessian-weighted shared-tree Newton leaf refinement + bank-local residual-tree expansion via Flower) is SAFARI's intended primary APP federated-learning algorithm.

## Active Authoritative Documentation

- **Restoration & Removal Audit**: [SAFARI_R5_HYBRID_RESTORATION.md](SAFARI_R5_HYBRID_RESTORATION.md)
- **FedGBDT-Hybrid Experiment & Mentor Demo Report**: [SAFARI_FEDGBDT_HYBRID_EXPERIMENT.md](SAFARI_FEDGBDT_HYBRID_EXPERIMENT.md)
- **Restored Architecture Report**: [SAFARI_RESTORED_ARCHITECTURE_REPORT.md](SAFARI_RESTORED_ARCHITECTURE_REPORT.md)
- **SOC Dashboard Integration Report**: [SAFARI_RECOVERY_R6_SOC_INTEGRATION.md](SAFARI_RECOVERY_R6_SOC_INTEGRATION.md)
- **End-to-End Demo Guide**: [SAFARI_END_TO_END_DEMO_GUIDE.md](SAFARI_END_TO_END_DEMO_GUIDE.md)

## Verified Rollback Snapshot

Before removal, all 48 obsolete R5 DP files (source, sandbox artifacts, tests, and documentation) were archived with SHA-256 verification (`0` mismatches) in the conversation scratch rollback snapshot (`r5_dp_rollback_snapshot_20261122/rollback_manifest.json`). Shared historical `app_fl/` modules and all original production models (`models/app/**`, `serving/npa_model/**`) remain completely preserved and untouched.
