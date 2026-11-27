"""Read-only loader for completed historical NPA Federated Learning simulation rounds.

Sources (read-only, never mutated):
  - Phase C2.3 (NON-PRIVATE EXPERIMENTAL, flwr 1.39.0 Message API, 3-bank fixed-topology
    LightGBM sufficient-statistics Newton leaf refinement):
      * scratch/npa_phase_c2_3/results/stage_d_ext_lgbm50_r5_summary.json  (NPA_REF_LGBM_50, Rounds 0..5)
      * scratch/npa_phase_c2_3/results/stage_d_ext_lgbm100_r5_summary.json (NPA_REF_LGBM_100, Rounds 0..5)
      * scratch/npa_phase_c2_2/results/c2_2_experiment_summary.json        (bank positive counts)
  - Phase C2.4B-1 (SYNTHETIC_ONLY Pilot-A applicant-level DP-FL verification):
      * scratch/npa_phase_c2_4b1/results/c2_4b1_verification_evidence.json

Governance boundaries preserved strictly:
  - Protected PHASE_B_TEST is never accessed.
  - Protected Pilot-B Run 1 and live R4 real-data NPA FL remain NOT EXECUTED / BLOCKED
    pending written owner authorization & Ed25519 governance receipt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from serving.stream.contracts import get_npa_dataset_authorization_status

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
C2_3_RESULTS_DIR = PROJECT_ROOT / "scratch" / "npa_phase_c2_3" / "results"
C2_2_SUMMARY_PATH = PROJECT_ROOT / "scratch" / "npa_phase_c2_2" / "results" / "c2_2_experiment_summary.json"
C2_4B1_EVIDENCE_PATH = PROJECT_ROOT / "scratch" / "npa_phase_c2_4b1" / "results" / "c2_4b1_verification_evidence.json"
NPA_PER_BANK_ANALYSIS_PATH = (
    PROJECT_ROOT / "serving" / "simulation_data" / "r5_hybrid_experiment" / "npa_per_bank_evaluation_analysis.json"
)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _extract_c2_3_model_series(
    raw: Dict[str, Any],
    stage_label: str,
    bank_positives: Dict[str, int],
) -> Dict[str, Any]:
    opt = raw.get("optimizer_config") or {}
    r0 = raw.get("round_0_baseline") or {}
    r0_val = r0.get("validation_metrics") or {}
    r0_fpr = r0_val.get("operating_points_target_fpr") or {}
    rounds_raw = raw.get("rounds") or []

    progression: List[Dict[str, Any]] = [
        {
            "round_id": 0,
            "stage_note": "Round 0 (Reference Baseline)",
            "status": "BASELINE",
            "accepted": True,
            "model_changed": False,
            "model_version": str(r0.get("model_version") or "")[:16],
            "roc_auc": round(float(r0_val.get("roc_auc", 0.0)), 6),
            "pr_auc": round(float(r0_val.get("pr_auc", 0.0)), 6),
            "weighted_log_loss": round(float(r0_val.get("weighted_log_loss_mean", 0.0)), 6),
            "weighted_loss_delta": 0.0,
            "max_abs_leaf_delta": 0.0,
            "num_clipped_leaves": 0,
            "max_abs_margin_shift": 0.0,
            "mean_abs_margin_shift": 0.0,
            "recall_at_01_fpr": round(float((r0_fpr.get("fpr_01pct") or {}).get("recall", 0.0)), 6),
            "recall_at_05_fpr": round(float((r0_fpr.get("fpr_05pct") or {}).get("recall", 0.0)), 6),
            "recall_at_10_fpr": round(float((r0_fpr.get("fpr_10pct") or {}).get("recall", 0.0)), 6),
            "precision_at_05_fpr": round(float((r0_fpr.get("fpr_05pct") or {}).get("precision", 0.0)), 6),
            "round_runtime_sec": 0.0,
            "outbound_proto_bytes": 0,
            "inbound_proto_bytes": 0,
        }
    ]

    for rd in rounds_raw:
        vm = rd.get("validation_metrics") or {}
        tfpr = vm.get("operating_points_target_fpr") or {}
        tr = rd.get("transport") or {}
        rid = int(rd.get("round_id", 0))
        note = f"Round {rid}"
        if rid == 1:
            note = "Round 1 (Matches Stage A Smoke)"
        elif rid == 3:
            note = "Round 3 (Matches Stage B/C Primary)"
        elif rid == 5:
            note = "Round 5 (Stage D Final)"
        progression.append(
            {
                "round_id": rid,
                "stage_note": note,
                "status": str(rd.get("status", "ACCEPTED")),
                "accepted": bool(rd.get("accepted", False)),
                "model_changed": bool(rd.get("model_changed", False)),
                "model_version": str(rd.get("resulting_model_version") or "")[:16],
                "roc_auc": round(float(vm.get("roc_auc", 0.0)), 6),
                "pr_auc": round(float(vm.get("pr_auc", 0.0)), 6),
                "weighted_log_loss": round(float(vm.get("weighted_log_loss_mean", 0.0)), 6),
                "weighted_loss_delta": round(float(rd.get("weighted_loss_delta", 0.0)), 6),
                "max_abs_leaf_delta": round(float(rd.get("max_abs_leaf_delta", 0.0)), 6),
                "num_clipped_leaves": int(rd.get("num_clipped_leaves", 0)),
                "max_abs_margin_shift": round(float(rd.get("max_abs_margin_shift", 0.0)), 6),
                "mean_abs_margin_shift": round(float(rd.get("mean_abs_margin_shift", 0.0)), 6),
                "recall_at_01_fpr": round(float((tfpr.get("fpr_01pct") or {}).get("recall", 0.0)), 6),
                "recall_at_05_fpr": round(float((tfpr.get("fpr_05pct") or {}).get("recall", 0.0)), 6),
                "recall_at_10_fpr": round(float((tfpr.get("fpr_10pct") or {}).get("recall", 0.0)), 6),
                "precision_at_05_fpr": round(float((tfpr.get("fpr_05pct") or {}).get("precision", 0.0)), 6),
                "round_runtime_sec": round(float(rd.get("round_runtime_sec", 0.0)), 3),
                "outbound_proto_bytes": int(tr.get("total_outbound_proto_bytes", 0)),
                "inbound_proto_bytes": int(tr.get("total_inbound_proto_bytes", 0)),
            }
        )

    last_rd = rounds_raw[-1] if rounds_raw else {}
    last_contrib = last_rd.get("client_contributions") or {}
    last_transport = last_rd.get("transport") or {}
    outbound_map = last_transport.get("outbound_proto_bytes") or {}
    inbound_map = last_transport.get("inbound_proto_bytes") or {}

    per_bank_clients: Dict[str, Dict[str, Any]] = {}
    for bank_id, info in last_contrib.items():
        n_samp = int(info.get("num_samples", 0))
        n_pos = int(bank_positives.get(bank_id, 0))
        inb_bytes = next(
            (int(v) for k, v in inbound_map.items() if str(k).startswith(bank_id)),
            0,
        )
        per_bank_clients[bank_id] = {
            "bank_id": bank_id,
            "num_samples": n_samp,
            "num_positives": n_pos,
            "default_rate": round(n_pos / n_samp, 6) if n_samp > 0 and n_pos > 0 else None,
            "sample_share": round(float(info.get("sample_share", 0.0)), 6),
            "hess_curvature_share": round(float(info.get("hess_curvature_share", 0.0)), 6),
            "grad_l1_share": round(float(info.get("grad_l1_share", 0.0)), 6),
            "client_compute_sec_last_round": round(float(info.get("client_compute_sec", 0.0)), 3),
            "outbound_proto_bytes": int(outbound_map.get(bank_id, 0)),
            "inbound_proto_bytes": inb_bytes,
        }

    first_pt = progression[0]
    final_pt = progression[-1]
    accepted_count = sum(1 for rd in rounds_raw if rd.get("accepted"))
    clipped_total = sum(int(rd.get("num_clipped_leaves", 0)) for rd in rounds_raw)

    return {
        "model_name": str(raw.get("model_name")),
        "stage_label": stage_label,
        "notice": str(raw.get("notice", "NON-PRIVATE EXPERIMENTAL")),
        "num_trees": int(opt.get("num_trees", 0)),
        "total_leaves": int(opt.get("total_leaves", 0)),
        "base_eta": float(opt.get("base_eta", 0.5)),
        "effective_step_size": float(opt.get("effective_step_size", 0.0)),
        "l2_reg": float(opt.get("l2_reg", 10.0)),
        "max_abs_leaf_delta_cap": float(opt.get("max_abs_leaf_delta_cap", 0.05)),
        "scale_pos_weight": round(float(opt.get("scale_pos_weight", 0.0)), 4),
        "dp_enabled": bool(opt.get("dp_enabled", False)),
        "topology_fingerprint": str(raw.get("topology_fingerprint") or ""),
        "reference_model_sha256": str((raw.get("reference_provenance") or {}).get("reference_model_sha256") or ""),
        "final_model_version": str(raw.get("final_model_version") or ""),
        "rounds_completed": len(rounds_raw),
        "rounds_accepted": accepted_count,
        "total_clipped_leaves": clipped_total,
        "total_runtime_sec": round(float(raw.get("total_runtime_sec", 0.0)), 3),
        "validation_monitor_samples": int(r0_val.get("n_samples", 0)),
        "validation_monitor_positives": int(r0_val.get("n_positives", 0)),
        "summary_deltas": {
            "baseline_roc_auc": first_pt["roc_auc"],
            "final_roc_auc": final_pt["roc_auc"],
            "roc_auc_delta": round(final_pt["roc_auc"] - first_pt["roc_auc"], 6),
            "baseline_pr_auc": first_pt["pr_auc"],
            "final_pr_auc": final_pt["pr_auc"],
            "pr_auc_delta": round(final_pt["pr_auc"] - first_pt["pr_auc"], 6),
            "baseline_weighted_log_loss": first_pt["weighted_log_loss"],
            "final_weighted_log_loss": final_pt["weighted_log_loss"],
            "weighted_log_loss_delta": round(final_pt["weighted_log_loss"] - first_pt["weighted_log_loss"], 6),
        },
        "flower_runtime": raw.get("flower_runtime") or {},
        "three_bank_clients": per_bank_clients,
        "rounds": progression,
    }


def _extract_pilot_a_synthetic_dp_runs(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    runs = raw.get("pilot_a_synthetic_runs") or {}
    ordered_keys = [
        ("nonprivate_synthetic_control", "Non-Private Control (Synthetic)", None),
        ("pilot_a_dp_add_eps_2", "Pilot-A Applicant-Level DP (ε = 2.0)", 2.0),
        ("pilot_a_dp_add_eps_4", "Pilot-A Applicant-Level DP (ε = 4.0)", 4.0),
        ("pilot_a_dp_add_eps_8", "Pilot-A Applicant-Level DP (ε = 8.0)", 8.0),
    ]
    out: List[Dict[str, Any]] = []
    for key, label, target_eps in ordered_keys:
        entry = runs.get(key)
        if not entry:
            continue
        r0 = entry.get("round_0_val") or {}
        fin = entry.get("final_val") or {}
        dp = entry.get("dp_accounting") or {}
        accepted = entry.get("rounds_accepted") or []
        out.append(
            {
                "run_id": key,
                "label": label,
                "notice": str(entry.get("notice") or ""),
                "dp_enabled": target_eps is not None,
                "target_epsilon_add_remove": target_eps,
                "certified_epsilon_add_remove": round(float(dp["cumulative_epsilon_add_remove"]), 4)
                if "cumulative_epsilon_add_remove" in dp
                else None,
                "certified_epsilon_replacement": round(float(dp["cumulative_epsilon_intra_replacement"]), 4)
                if "cumulative_epsilon_intra_replacement" in dp
                else None,
                "sigma_grad": round(float(dp["sigma_grad"]), 2) if "sigma_grad" in dp else None,
                "sigma_hess": round(float(dp["sigma_hess"]), 2) if "sigma_hess" in dp else None,
                "rounds_completed": len(accepted),
                "rounds_accepted": sum(1 for a in accepted if a),
                "val_samples": int(fin.get("n_samples", r0.get("n_samples", 0))),
                "baseline_roc_auc": round(float(r0.get("roc_auc", 0.0)), 6),
                "final_roc_auc": round(float(fin.get("roc_auc", 0.0)), 6),
                "roc_auc_delta": round(float(fin.get("roc_auc", 0.0)) - float(r0.get("roc_auc", 0.0)), 6),
                "baseline_pr_auc": round(float(r0.get("pr_auc", 0.0)), 6),
                "final_pr_auc": round(float(fin.get("pr_auc", 0.0)), 6),
                "pr_auc_delta": round(float(fin.get("pr_auc", 0.0)) - float(r0.get("pr_auc", 0.0)), 6),
                "baseline_log_loss": round(float(r0.get("weighted_log_loss_mean", 0.0)), 6),
                "final_log_loss": round(float(fin.get("weighted_log_loss_mean", 0.0)), 6),
                "log_loss_delta": round(
                    float(fin.get("weighted_log_loss_mean", 0.0)) - float(r0.get("weighted_log_loss_mean", 0.0)), 6
                ),
                "final_model_version": str(entry.get("final_model_version") or "")[:16],
            }
        )
    return out


def load_npa_historical_fl_rounds() -> Dict[str, Any]:
    """Loads completed historical NPA Phase C2.3 (non-private Flower) and C2.4B-1 (synthetic DP) rounds read-only."""
    c2_2_raw = _read_json(C2_2_SUMMARY_PATH) or {}
    c2_2_clients = ((c2_2_raw.get("models") or {}).get("NPA_REF_LGBM_50") or {}).get("client_summaries") or {}
    bank_positives = {b: int((c2_2_clients.get(b) or {}).get("num_positives", 0)) for b in ("client_1", "client_2", "client_3")}

    lgbm50_raw = _read_json(C2_3_RESULTS_DIR / "stage_d_ext_lgbm50_r5_summary.json")
    lgbm100_raw = _read_json(C2_3_RESULTS_DIR / "stage_d_ext_lgbm100_r5_summary.json")
    c2_4b1_raw = _read_json(C2_4B1_EVIDENCE_PATH)
    per_bank_analysis = _read_json(NPA_PER_BANK_ANALYSIS_PATH) or {}
    per_bank_models = per_bank_analysis.get("models") or {}

    models: Dict[str, Dict[str, Any]] = {}
    if lgbm50_raw:
        m50 = _extract_c2_3_model_series(
            lgbm50_raw,
            stage_label="Phase C2.3 Stage D (5-Round 50-Tree Reference)",
            bank_positives=bank_positives,
        )
        pb50 = per_bank_models.get("NPA_REF_LGBM_50") or {}
        if pb50:
            m50["thresholds"] = pb50.get("thresholds")
            m50["validation_overall"] = pb50.get("validation_overall")
            m50["per_bank_validation"] = pb50.get("per_bank_validation")
            m50["per_bank_local_verification"] = pb50.get("per_bank_local_verification")
        models["NPA_REF_LGBM_50"] = m50
    if lgbm100_raw:
        m100 = _extract_c2_3_model_series(
            lgbm100_raw,
            stage_label="Phase C2.3 Stage D (5-Round 100-Tree Reference)",
            bank_positives=bank_positives,
        )
        pb100 = per_bank_models.get("NPA_REF_LGBM_100") or {}
        if pb100:
            m100["thresholds"] = pb100.get("thresholds")
            m100["validation_overall"] = pb100.get("validation_overall")
            m100["per_bank_validation"] = pb100.get("per_bank_validation")
            m100["per_bank_local_verification"] = pb100.get("per_bank_local_verification")
        models["NPA_REF_LGBM_100"] = m100

    pilot_a_runs = _extract_pilot_a_synthetic_dp_runs(c2_4b1_raw) if c2_4b1_raw else []
    available = bool(models)
    npa_auth = get_npa_dataset_authorization_status()
    is_authorized = bool(npa_auth.get("authorized_for_real_data_ingestion"))

    total_bank_samples = 0
    total_bank_positives = 0
    if "NPA_REF_LGBM_50" in models:
        for b_info in models["NPA_REF_LGBM_50"]["three_bank_clients"].values():
            total_bank_samples += int(b_info.get("num_samples", 0))
            total_bank_positives += int(b_info.get("num_positives", 0))

    disclosure = (
        "Owner data-use authorization is VERIFIED (docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json). "
        "Phase C2.3 executed genuine 5-round three-bank Flower (1.39.0) federated leaf-refinement rounds "
        "across NPA_REF_LGBM_50 (50 trees, 1,248 leaves) and NPA_REF_LGBM_100 (100 trees, 2,421 leaves) "
        "without transferring raw applicant records. Per-bank Recall and Measured FPR bars are computed directly "
        "from saved Round 0 vs Round 5 LightGBM checkpoints on the 41,735-row validation monitor (protected "
        "PHASE_B_TEST never accessed). Phase C2.3 runs remain honestly classified NON-PRIVATE EXPERIMENTAL; "
        "production auto-deployment stays disabled until formal DP promotion gates are signed."
        if is_authorized
        else (
            "Phase C2.3 executed genuine 5-round three-bank Flower (1.39.0) federated leaf-refinement simulations "
            "across NPA_REF_LGBM_50 (50 trees, 1,248 leaves) and NPA_REF_LGBM_100 (100 trees, 2,421 leaves) "
            "without transferring raw applicant records. All C2.3 runs are strictly NON-PRIVATE EXPERIMENTAL and "
            "evaluated only on the 41,735-row server validation monitor (protected PHASE_B_TEST never accessed). "
            "Phase C2.4B-1 Pilot-A DP-FL runs are SYNTHETIC_ONLY mechanism verification. Protected Pilot-B Run 1 "
            "and live R4 NPA FL remain BLOCKED pending written owner data-use authorization."
        )
    )

    return {
        "available": available,
        "data_authorization_status": npa_auth["status"],
        "authorized": is_authorized,
        "phase_reference": "Phase C2.3 (Flower 1.39.0 Three-Bank Simulation) + Phase C2.4B-1 (Pilot-A Synthetic DP)",
        "algorithm": "Fixed-Topology Sufficient-Statistics Newton Leaf Refinement (NPASufficientStatsStrategy)",
        "privacy_classification": "NON_PRIVATE_EXPERIMENTAL_SIMULATION",
        "dp_enabled_in_c2_3": False,
        "protected_pilot_b_executed": False,
        "protected_test_accessed": False,
        "deployed_in_production": False,
        "total_bank_local_samples": total_bank_samples,
        "total_bank_local_positives": total_bank_positives,
        "provenance_disclosure": disclosure,
        "default_model": "NPA_REF_LGBM_50" if "NPA_REF_LGBM_50" in models else (next(iter(models.keys()), None)),
        "models": models,
        "pilot_a_synthetic_dp": {
            "available": bool(pilot_a_runs),
            "scope": "SYNTHETIC_ONLY",
            "protected_cohort_data_accessed": False,
            "runs": pilot_a_runs,
        },
    }
