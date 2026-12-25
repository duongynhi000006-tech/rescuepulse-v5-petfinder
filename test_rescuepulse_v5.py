#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RescuePulse V5 Unified -- Airgapped Clean-Room Verification & Parity Test Suite.

Validates:
  1. Preserved V3 147f 3-family edge core (`289.16 KB`, `QWK 0.40327`, `Chronic AUC 0.77949`,
     `ECE 0.00637`, live `Python == Node.js V8 <= 1e-12` parity, `<canvas>` RGBA dHash parity,
     trilingual `EN/BM/ZH` SVG Kennel QR parity, and `25/25` 4-layer CSR anti-fraud parity).
  2. Full-14,993 causal econometrics receipts (`0` RescuerID overlap, Simpson's Paradox reversal,
     strictly positive `AIPW ATE` 95% CI, `Max IPW SMD < 0.10`, `CATE` Qini/AUUC dominance over
     Popularity-First, exact `14` Malaysian states summing to `14,993`).
  3. Explicit parametric honesty on 12-month Beta-Geometric sensitivity band (`is_empirical_cohort_measurement=False`,
     monotone ordering `conservative < base < optimistic`).
  4. Strict-CSP zero-CDN deployable `web/index.html` (`node --check` on all inline `<script>` blocks,
     `0` external CDN URLs, `0` forbidden strings, `<canvas>` + Kennel QR + Tab 6 present).
  5. Offline Kaggle `.ipynb` & `kernel-metadata.json` (`enable_gpu=false`, `enable_internet=false`).
  6. Fail-closed CLI exit code `2` on tampered JSON, sensitive path segments, and stage writes.
"""

import sys

sys.dont_write_bytecode = True

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from rescuepulse_v5.causal_14993 import (
    compute_beta_geometric_survival,
    compute_parametric_retention_sensitivity_band,
)
from rescuepulse_v5.v3_edge_parity import verify_v3_core_parity_and_antifraud
from rescuepulse_v5_cli import STAGE_ROOT, validate_safe_output_path, verify_unified_metrics_dict


class TestRescuePulseV5Unified(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics_path = STAGE_ROOT / "artifacts" / "rescuepulse_v5_unified_metrics.json"
        cls.metrics = json.loads(cls.metrics_path.read_text(encoding="utf-8"))

    def test_01_unified_metrics_invariants(self) -> None:
        ok, errs = verify_unified_metrics_dict(self.metrics)
        self.assertTrue(ok, f"Invariant failures: {errs}")

    def test_02_preserved_v3_147f_py_js_parity_and_25_antifraud(self) -> None:
        res = verify_v3_core_parity_and_antifraud(STAGE_ROOT / "v3_core")
        self.assertEqual(res["v3_pinned_verification_status"], "PASS")
        self.assertTrue(res["model_footprint_within_350kb"])
        self.assertEqual(res["feature_count"], 147)
        self.assertEqual(res["official_profiles_audited"], 28877)
        self.assertTrue(res["py_vs_js_parity"]["within_1e12_gate"])
        self.assertEqual(res["py_vs_js_parity"]["class_mismatches"], 0)
        self.assertTrue(res["antifraud_4layer_25cases"]["all_25_matched"])
        self.assertEqual(res["antifraud_4layer_25cases"]["total_cases"], 25)
        self.assertEqual(res["antifraud_4layer_25cases"]["passed_expectations"], 25)
        self.assertEqual(res["antifraud_4layer_25cases"]["py_vs_js_mismatches"], 0)

    def test_03_full_14993_simpson_paradox_and_ipw_balance(self) -> None:
        c14 = self.metrics["causal_14993"]
        prov = c14["dataset_provenance"]
        self.assertEqual(prov["official_train_rows"], 14993)
        self.assertEqual(prov["train_test_rescuer_overlap"], 0)
        self.assertEqual(prov["sgkf_5fold_rescuer_overlaps"], [0, 0, 0, 0, 0])

        aipw = c14["simpson_paradox_aipw"]
        self.assertLess(aipw["naive_unadjusted_diff"], 0.0)
        self.assertGreater(aipw["puppy_0_3m_stratified_diff"], 0.0)
        self.assertGreater(aipw["adult_ge4m_stratified_diff"], 0.0)
        self.assertGreater(aipw["aipw_ate"], 0.03)
        self.assertGreater(aipw["aipw_ci95_low"], 0.0)
        self.assertGreater(aipw["aipw_z_stat"], 4.0)
        self.assertEqual(aipw["n_rescuer_clusters"], 5595)
        self.assertGreater(aipw["aipw_se_clustered"], aipw["aipw_se"])
        self.assertGreater(aipw["aipw_ci95_clustered_low"], 0.02)
        self.assertGreater(aipw["aipw_z_clustered"], 3.5)
        self.assertLess(aipw["aipw_p_clustered"], 0.001)
        self.assertLess(aipw["max_smd_after_ipw"], 0.08)
        self.assertGreater(aipw["max_smd_before_ipw"], 0.60)
        self.assertEqual(len(aipw["smd_after_ipw"]), 13)

    def test_04_full_14993_unbiased_dr_qini_and_14_state_equity(self) -> None:
        c14 = self.metrics["causal_14993"]
        cate = c14["cate_qini_uplift_targeting"]
        pol = cate["unbiased_observed_dr_qini_policies"]
        self.assertGreater(
            pol["RiskWeighted_CATE_v5"]["top_30pct_dr_psi"],
            pol["Popularity_youth_first"]["top_30pct_dr_psi"],
        )
        self.assertGreater(
            pol["RiskWeighted_CATE_v5"]["top_30pct_dr_psi"],
            pol["Uniform_random"]["top_30pct_dr_psi"],
        )
        self.assertGreater(
            pol["RiskWeighted_CATE_v5"]["auuc_dr_psi"],
            pol["Uniform_random"]["auuc_dr_psi"],
        )
        self.assertGreater(pol["RiskWeighted_CATE_v5"]["qini_excess_over_random_dr_psi"], 0.0)
        self.assertGreater(pol["Chronic_risk_first_oof"]["qini_excess_over_random_dr_psi"], 0.0)
        self.assertGreater(pol["CATE_linear_oof"]["qini_excess_over_random_dr_psi"], 0.0)
        self.assertLess(pol["Popularity_youth_first"]["qini_excess_over_random_dr_psi"], 0.0)
        self.assertEqual(
            cate["expected_cate_policy_projection_knapsack"]["evaluation_type"],
            "model_projected_policy_simulation",
        )

        geo = c14["malaysia_14_state_geographic_equity"]
        self.assertEqual(geo["populated_states_count"], 14)
        self.assertEqual(sum(s["rescues_count"] for s in geo["per_state_audit"]), 14993)
        self.assertEqual(
            geo["klang_valley_summary"]["rescues_count"]
            + geo["non_klang_valley_summary"]["rescues_count"],
            14993,
        )

    def test_05_parametric_retention_sensitivity_honesty_and_monotonicity(self) -> None:
        sens = compute_parametric_retention_sensitivity_band(months=12)
        self.assertFalse(sens["is_empirical_cohort_measurement"])
        self.assertIn("Parametric", sens["disclosure"])
        band = sens["summary_band_v5_m12_retention_pct"]
        self.assertLess(band["conservative"], band["base"])
        self.assertLess(band["base"], band["optimistic"])
        curve = compute_beta_geometric_survival(0.105, 0.250, months=12)
        self.assertEqual(len(curve), 12)
        for a, b in zip(curve, curve[1:]):
            self.assertGreaterEqual(a, b)

    def test_06_static_csp_web_bundle_and_js_syntax(self) -> None:
        idx_path = STAGE_ROOT / "web" / "index.html"
        hdr_path = STAGE_ROOT / "web" / "_headers"
        noj_path = STAGE_ROOT / "web" / ".nojekyll"
        self.assertTrue(idx_path.exists() and hdr_path.exists() and noj_path.exists())
        html_text = idx_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", html_text)
        self.assertIn("default-src 'none'", html_text)
        self.assertIn("<canvas", html_text)
        self.assertIn("DUITNOW / VET QR", html_text)
        self.assertIn('id="tab-causal"', html_text)
        self.assertNotIn("https://cdn", html_text)
        self.assertNotIn("unpkg.com", html_text)
        self.assertNotIn("jsdelivr", html_text)
        self.assertNotIn("RescuePulse Edge V3", html_text)
        self.assertNotRegex(html_text, re.compile(r"gio\s+VN|CHUA\s+NOP", re.IGNORECASE))

        # Check JS syntax of every inline <script> block via node --check
        node_bin = shutil.which("node")
        if node_bin:
            scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html_text)
            self.assertGreaterEqual(len(scripts), 2)
            with tempfile.TemporaryDirectory(prefix="rp5_jschk_") as tmpd:
                for idx, sc in enumerate(scripts):
                    sp = Path(tmpd) / f"block_{idx}.js"
                    sp.write_text(sc, encoding="utf-8")
                    pr = subprocess.run(
                        [node_bin, "--check", str(sp)], capture_output=True, text=True, timeout=15
                    )
                    self.assertEqual(pr.returncode, 0, f"JS block {idx} failed: {pr.stderr}")

    def test_07_public_self_contained_kaggle_notebook_and_standalone_exec(self) -> None:
        meta = json.loads((STAGE_ROOT / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertIs(meta["is_private"], False)
        self.assertIs(meta["enable_gpu"], False)
        self.assertIs(meta["enable_tpu"], False)
        self.assertIs(meta["enable_internet"], False)
        self.assertEqual(meta["code_file"], "rescuepulse_v5_offline_notebook.ipynb")

        nb_raw = (STAGE_ROOT / "rescuepulse_v5_offline_notebook.ipynb").read_text(encoding="utf-8")
        self.assertNotRegex(nb_raw, re.compile(r"/opt/[a-z0-9_]+|/home/[a-z0-9_]+|C:\\\\", re.IGNORECASE))
        nb = json.loads(nb_raw)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        # Execute ONLY the standalone .ipynb inside a clean empty temp directory (no sibling modules!)
        with tempfile.TemporaryDirectory(prefix="rp5_nb_iso_") as tmpd:
            code_parts = [
                "".join(c.get("source", []))
                for c in nb["cells"]
                if c.get("cell_type") == "code"
            ]
            extracted_py = Path(tmpd) / "standalone_notebook_cells.py"
            extracted_py.write_text("\n\n".join(code_parts) + "\n", encoding="utf-8")
            env_iso = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1",
            }
            pr = subprocess.run(
                [sys.executable, "-O", "-B", "-W", "error", str(extracted_py)],
                cwd=tmpd,
                env=env_iso,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(pr.returncode, 0, f"Standalone .ipynb execution failed: {pr.stderr}\n{pr.stdout}")
            self.assertIn("RESCUEPULSE_V5_KAGGLE_NOTEBOOK_PASS", pr.stdout)
            self.assertIn("STANDALONE_KAGGLE_MODE", pr.stdout)

    def test_08_cli_fail_closed_tamper_and_sensitive_path_guards(self) -> None:
        for bad in (
            "/tmp/kaggle_dump.json",
            "/tmp/my_token.json",
            "/tmp/secret_out.json",
            "/tmp/api_key.json",
            "/tmp/env_leak.json",
            "/tmp/../escape.json",
        ):
            with self.assertRaises(ValueError):
                validate_safe_output_path(bad)

        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(STAGE_ROOT)
        with tempfile.TemporaryDirectory(prefix="rp5_cli_") as tmpd:
            # 1. Tampered metrics -> rc=2
            tampered = json.loads(json.dumps(self.metrics))
            tampered["causal_14993"]["parametric_donor_retention_sensitivity"][
                "is_empirical_cohort_measurement"
            ] = True
            t_path = Path(tmpd) / "tampered.json"
            t_path.write_text(json.dumps(tampered), encoding="utf-8")
            r_bad = subprocess.run(
                [sys.executable, "-B", "rescuepulse_v5_cli.py", "--verify-pinned", "--metrics-json", str(t_path)],
                cwd=str(STAGE_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_bad.returncode, 2)

            # 2. Sensitive output path -> rc=2
            r_sens = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "rescuepulse_v5_cli.py",
                    "--build-notebook",
                    "--metrics-json",
                    str(self.metrics_path),
                    "--out-ipynb",
                    str(Path(tmpd) / "kaggle_token_leak.ipynb"),
                ],
                cwd=str(STAGE_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_sens.returncode, 2)

            # 3. Protected stage write without --allow-stage-write -> rc=2
            r_ro = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "rescuepulse_v5_cli.py",
                    "--build-notebook",
                    "--metrics-json",
                    str(self.metrics_path),
                    "--out-ipynb",
                    str(STAGE_ROOT / "artifacts" / "blocked.ipynb"),
                ],
                cwd=str(STAGE_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_ro.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
