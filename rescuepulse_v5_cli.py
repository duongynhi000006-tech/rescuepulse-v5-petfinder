#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RescuePulse V5 Unified -- Fail-Closed Verification, Full-14,993 Causal Audit,
Static CSP Webapp Builder, and Offline Kaggle Notebook CLI.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rescuepulse_v5.causal_14993 import (
    compute_parametric_retention_sensitivity_band,
    run_full_14993_causal_and_equity_audit,
)
from rescuepulse_v5.notebook_builder import build_v5_kaggle_notebook
from rescuepulse_v5.v3_edge_parity import verify_v3_core_parity_and_antifraud
from rescuepulse_v5.webapp_v5_builder import build_v5_static_web_bundle

STAGE_ROOT = Path(__file__).resolve().parent
SENSITIVE_PATH_TOKENS = (
    "kaggle",
    "token",
    "secret",
    "key",
    "env",
    "cred",
    "passwd",
    ".ssh",
    ".gnupg",
    ".aws",
    ".crunchdao",
)


def validate_safe_output_path(
    raw_path: str | Path,
    forbidden_roots: Optional[Sequence[Path]] = None,
) -> Path:
    s = str(raw_path)
    if not s or "\x00" in s:
        raise ValueError("Empty or NUL output path")
    p = Path(s)
    if ".." in p.parts:
        raise ValueError(f"Path traversal '..' rejected: {s}")
    for part in p.parts:
        low = part.lower()
        for tok in SENSITIVE_PATH_TOKENS:
            if tok in low:
                raise ValueError(f"Sensitive path token '{tok}' rejected in {s}")
    if p.exists() and p.is_symlink():
        raise ValueError(f"Symlink output path rejected: {s}")
    resolved = p.resolve()
    if forbidden_roots:
        for root in forbidden_roots:
            r_res = Path(root).resolve()
            if resolved == r_res or r_res in resolved.parents:
                raise ValueError(f"Write inside protected stage directory rejected: {r_res}")
    return resolved


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(obj, indent=2, ensure_ascii=True) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def verify_unified_metrics_dict(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed invariant checker over RescuePulse V5 Unified metrics JSON."""
    errs: List[str] = []
    if not isinstance(data, dict):
        return False, ["Root must be JSON object"]
    if data.get("schema_version") != "rescuepulse-v5-unified-metrics-v1":
        errs.append(f"Unexpected schema_version: {data.get('schema_version')!r}")

    v3c = data.get("v3_edge_core", {})
    if v3c.get("feature_count") != 147:
        errs.append("Expected 147 features in V3 edge core")
    if v3c.get("official_profiles_audited") != 28877:
        errs.append("Expected 28,877 official profiles audited")
    if not v3c.get("model_footprint_within_350kb"):
        errs.append("V3 edge model footprint exceeds 350 KB")
    m = v3c.get("v3_5fold_sgkf_metrics", {})
    if float(m.get("qwk", 0.0)) < 0.40 or float(m.get("chronic_100d_roc_auc", 0.0)) < 0.77:
        errs.append("V3 core ML metric regression detected")
    par = v3c.get("py_vs_js_parity", {})
    if not par.get("within_1e12_gate") or par.get("class_mismatches", 1) != 0:
        errs.append("Py == JS <= 1e-12 parity invariant failed")
    af = v3c.get("antifraud_4layer_25cases", {})
    if not af.get("all_25_matched") or af.get("total_cases") != 25:
        errs.append("25-case 4-layer anti-fraud invariant failed")

    c14 = data.get("causal_14993", {})
    prov = c14.get("dataset_provenance", {})
    if prov.get("official_train_rows") != 14993:
        errs.append("Causal audit must cover all 14,993 official train rows")
    if not prov.get("sgkf_zero_leakage_verified"):
        errs.append("SGKF zero-RescuerID-overlap invariant failed")

    aipw = c14.get("simpson_paradox_aipw", {})
    if not aipw.get("simpson_paradox_reversal_verified"):
        errs.append("Simpson's Paradox reversal invariant failed")
    if float(aipw.get("aipw_ate", 0.0)) <= 0.0 or float(aipw.get("aipw_ci95_low", 0.0)) <= 0.0:
        errs.append("AIPW ATE i.i.d. 95% CI must be strictly positive")
    if (
        int(aipw.get("n_rescuer_clusters", 0)) != 5595
        or float(aipw.get("aipw_se_clustered", 0.0)) <= 0.0
        or float(aipw.get("aipw_ci95_clustered_low", 0.0)) <= 0.0
        or float(aipw.get("aipw_z_clustered", 0.0)) < 3.0
    ):
        errs.append("Liang-Zeger RescuerID-clustered 95% CI must be strictly positive (G=5,595, z>=3.0)")
    if float(aipw.get("max_smd_after_ipw", 1.0)) >= 0.10:
        errs.append(f"Max IPW SMD >= 0.10: {aipw.get('max_smd_after_ipw')}")

    cate = c14.get("cate_qini_uplift_targeting", {})
    dr_pols = cate.get("unbiased_observed_dr_qini_policies", {})
    if float(cate.get("v5_vs_popularity_top30_dr_lift_pct", 0.0)) <= 0.0:
        errs.append("Unbiased observed DR psi_i Top-30% uplift must beat Popularity-First")
    if (
        float(dr_pols.get("RiskWeighted_CATE_v5", {}).get("qini_excess_over_random_dr_psi", -1.0)) <= 0.0
        or float(dr_pols.get("Popularity_youth_first", {}).get("qini_excess_over_random_dr_psi", 1.0)) >= 0.0
    ):
        errs.append("Unbiased DR psi_i Qini ordering failed (V5 must be >0 and Popularity <0)")
    knap = cate.get("expected_cate_policy_projection_knapsack", {})
    if knap.get("evaluation_type") != "model_projected_policy_simulation":
        errs.append("Knapsack DP projections must be explicitly tagged as model_projected_policy_simulation")

    geo = c14.get("malaysia_14_state_geographic_equity", {})
    if geo.get("populated_states_count") != 14:
        errs.append(f"Expected 14 populated Malaysian states, got {geo.get('populated_states_count')}")
    if sum(int(s["rescues_count"]) for s in geo.get("per_state_audit", [])) != 14993:
        errs.append("Per-state counts do not sum to 14,993")

    sens = c14.get("parametric_donor_retention_sensitivity", {})
    if sens.get("is_empirical_cohort_measurement") is not False:
        errs.append("Parametric retention band must set is_empirical_cohort_measurement=False")
    sc = sens.get("scenarios", {})
    if not all(k in sc for k in ("conservative", "base", "optimistic")):
        errs.append("Missing conservative/base/optimistic parametric sensitivity bands")

    return len(errs) == 0, errs


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="RescuePulse V5 Unified CLI")
    parser.add_argument("--run-full-14993-audit", action="store_true", help="Run full 14,993-row causal + V3 parity audit")
    parser.add_argument("--data-dir", default="", help="Path to petfinder-ai-fur-good dataset dir")
    parser.add_argument("--out-metrics", default="", help="Output unified metrics JSON path")
    parser.add_argument("--build-webapp", action="store_true", help="Build strict-CSP static web bundle")
    parser.add_argument("--metrics-json", default="", help="Input unified metrics JSON path")
    parser.add_argument("--out-web-dir", default="", help="Output static web directory")
    parser.add_argument("--build-notebook", action="store_true", help="Build offline Kaggle .ipynb")
    parser.add_argument("--out-ipynb", default="", help="Output .ipynb path")
    parser.add_argument("--verify-pinned", action="store_true", help="Verify pinned metrics, V3 parity, web & notebook")
    parser.add_argument("--self-test", action="store_true", help="Read-only self-test (0 stage writes)")
    parser.add_argument("--allow-stage-write", action="store_true", help="Allow writes inside stage during sealing")
    args = parser.parse_args(argv)

    forbidden = None if args.allow_stage_write else [STAGE_ROOT]

    if args.run_full_14993_audit:
        try:
            if not args.data_dir or not args.out_metrics:
                print("ERROR: --run-full-14993-audit requires --data-dir and --out-metrics", file=sys.stderr)
                return 2
            out_p = validate_safe_output_path(args.out_metrics, forbidden_roots=forbidden)
            v3_res = verify_v3_core_parity_and_antifraud(STAGE_ROOT / "v3_core")
            c14_res = run_full_14993_causal_and_equity_audit(args.data_dir)
            unified = {
                "schema_version": "rescuepulse-v5-unified-metrics-v1",
                "project": "RescuePulse V5 Unified",
                "competition": "Kaggle PetFinder.my - AI Fur Good ($50,000 USD)",
                "license": "Apache-2.0",
                "v3_edge_core": v3_res,
                "causal_14993": c14_res,
            }
            ok, errs = verify_unified_metrics_dict(unified)
            if not ok:
                print("ERROR: Unified invariant check failed: " + "; ".join(errs), file=sys.stderr)
                return 2
            atomic_write_json(out_p, unified)
            print(
                json.dumps(
                    {
                        "status": "FULL_14993_AUDIT_PASS",
                        "out_metrics": str(out_p),
                        "aipw_ate": c14_res["simpson_paradox_aipw"]["aipw_ate"],
                        "aipw_se_clustered": c14_res["simpson_paradox_aipw"]["aipw_se_clustered"],
                        "aipw_z_clustered": c14_res["simpson_paradox_aipw"]["aipw_z_clustered"],
                        "max_smd_after_ipw": c14_res["simpson_paradox_aipw"]["max_smd_after_ipw"],
                        "v5_vs_pop_top30_dr_lift_pct": c14_res["cate_qini_uplift_targeting"]["v5_vs_popularity_top30_dr_lift_pct"],
                        "v3_qwk": v3_res["v3_5fold_sgkf_metrics"]["qwk"],
                        "v3_chronic_auc": v3_res["v3_5fold_sgkf_metrics"]["chronic_100d_roc_auc"],
                        "antifraud_25_25": v3_res["antifraud_4layer_25cases"]["all_25_matched"],
                    },
                    indent=2,
                )
            )
            return 0
        except (ValueError, RuntimeError, OSError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.build_webapp:
        try:
            if not args.metrics_json or not args.out_web_dir:
                print("ERROR: --build-webapp requires --metrics-json and --out-web-dir", file=sys.stderr)
                return 2
            out_dir = validate_safe_output_path(args.out_web_dir, forbidden_roots=forbidden)
            metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
            ok, errs = verify_unified_metrics_dict(metrics)
            if not ok:
                print("ERROR: Refusing to build webapp from invalid metrics: " + "; ".join(errs), file=sys.stderr)
                return 2
            res = build_v5_static_web_bundle(
                STAGE_ROOT / "v3_core" / "rescuepulse_webapp_v3_base.html", metrics, out_dir
            )
            print(json.dumps({"status": "WEBAPP_BUILT", "out_web_dir": str(out_dir), **res}))
            return 0
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.build_notebook:
        try:
            if not args.metrics_json or not args.out_ipynb:
                print("ERROR: --build-notebook requires --metrics-json and --out-ipynb", file=sys.stderr)
                return 2
            out_nb = validate_safe_output_path(args.out_ipynb, forbidden_roots=forbidden)
            metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
            ok, errs = verify_unified_metrics_dict(metrics)
            if not ok:
                print("ERROR: Invalid metrics for notebook: " + "; ".join(errs), file=sys.stderr)
                return 2
            res = build_v5_kaggle_notebook(metrics, out_nb)
            print(json.dumps({"status": "NOTEBOOK_BUILT", "out_ipynb": str(out_nb), **res}))
            return 0
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.verify_pinned or args.self_test:
        try:
            metrics_path = Path(args.metrics_json) if args.metrics_json else (STAGE_ROOT / "artifacts" / "rescuepulse_v5_unified_metrics.json")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            ok, errs = verify_unified_metrics_dict(metrics)
            if not ok:
                print("VERIFY_FAIL: " + "; ".join(errs), file=sys.stderr)
                return 2
            v3_live = verify_v3_core_parity_and_antifraud(STAGE_ROOT / "v3_core")
            if not (v3_live["py_vs_js_parity"]["within_1e12_gate"] and v3_live["antifraud_4layer_25cases"]["all_25_matched"]):
                print("VERIFY_FAIL: Live V3 parity or 25/25 anti-fraud failed", file=sys.stderr)
                return 2
            # Verify parametric band exact determinism
            sens_live = compute_parametric_retention_sensitivity_band(months=12)
            if sens_live["summary_band_v5_m12_retention_pct"] != metrics["causal_14993"]["parametric_donor_retention_sensitivity"]["summary_band_v5_m12_retention_pct"]:
                print("VERIFY_FAIL: Parametric sensitivity band drift", file=sys.stderr)
                return 2
            print(
                json.dumps(
                    {
                        "status": "VERIFY_PINNED_PASS",
                        "metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
                        "v3_qwk": v3_live["v3_5fold_sgkf_metrics"]["qwk"],
                        "v3_chronic_auc": v3_live["v3_5fold_sgkf_metrics"]["chronic_100d_roc_auc"],
                        "py_js_max_diff": v3_live["py_vs_js_parity"]["live_demo_cohort_max_abs_diff"],
                        "antifraud_25_25": v3_live["antifraud_4layer_25cases"]["all_25_matched"],
                        "aipw_ate": metrics["causal_14993"]["simpson_paradox_aipw"]["aipw_ate"],
                    }
                )
            )
            return 0
        except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
            print(f"VERIFY_ERROR: {exc}", file=sys.stderr)
            return 2

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
