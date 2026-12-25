#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
RescuePulse V5 Unified -- Strict-CSP Zero-CDN Static Web Bundle Builder (GitHub Pages Ready).

Preserves 100% of V3's bit-exact 147f edge survival ML engine, <canvas> photo coach,
trilingual EN/BM/ZH A6 Printable Kennel QR card, Shelter Batch Intake, Counterfactual What-If,
Corporate CSR Fair-Knapsack, and 4-Layer CSR Anti-Fraud Shield, while upgrading to V5 Unified:
  1. Injects strict Content-Security-Policy meta tag (`default-src 'none'`, zero external CDNs).
  2. Adds Tab 6 (`6. Causal AIPW, CATE & 14-State Equity (N=14,993)`) driven directly by the
     verified full-14,993 official dataset metrics (Simpson's Paradox AIPW ATE, 13-confounder
     Love-Plot IPW SMD bars, CATE Qini/AUUC uplift table, 14-state Malaysia geographic equity,
     and interactive Conservative / Base / Optimistic Parametric Beta-Geometric Sensitivity Band).
  3. Emits clean static hosting files: `index.html`, `_headers`, `.nojekyll`.
"""

import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
from typing import Any, Dict

CSP_META = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; '
    'img-src \'self\' data: blob:; connect-src \'none\';">'
)

HEADERS_TXT = (
    "/*\n"
    "  Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'none';\n"
    "  X-Content-Type-Options: nosniff\n"
    "  X-Frame-Options: DENY\n"
    "  Referrer-Policy: no-referrer\n"
)


def build_v5_static_web_bundle(
    v3_base_html_path: Path,
    unified_metrics: Dict[str, Any],
    out_web_dir: Path,
) -> Dict[str, Any]:
    """Builds strict-CSP zero-CDN `web/index.html`, `web/_headers`, and `web/.nojekyll`."""
    base_html = v3_base_html_path.read_text(encoding="utf-8")

    # 1. Inject strict CSP right after <meta charset="UTF-8">
    if '<meta charset="UTF-8">' not in base_html:
        raise ValueError("Unexpected base HTML header missing charset UTF-8")
    html_out = base_html.replace(
        '<meta charset="UTF-8">',
        '<meta charset="UTF-8">\n' + CSP_META,
        1,
    )

    # 2. Update top-level display branding cleanly to RescuePulse V5 Unified
    html_out = html_out.replace(
        "<title>RescuePulse Edge V3 -- PetFinder.my Trilingual (EN/BM/ZH) 147f 3-Family Survival ML, Printable Kennel QR &amp; 4-Layer CSR Clinic-Escrow</title>",
        "<title>RescuePulse V5 Unified -- PetFinder.my 147f Edge ML, 14,993-Row Causal AIPW, Trilingual Kennel QR &amp; CSR Escrow</title>",
        1,
    )
    html_out = html_out.replace(
        "RescuePulse Edge V3 -- Trilingual 147-Feature 3-Family Survival ML, Kennel QR &amp; Clinic-Escrow",
        "RescuePulse V5 Unified -- 147f Edge Survival ML, 14,993-Row Causal AIPW &amp; Trilingual Kennel QR",
        1,
    )
    html_out = html_out.replace(
        "brandTitle: 'RescuePulse Edge V3 -- Trilingual 147-Feature 3-Family Survival ML, Kennel QR & Clinic-Escrow'",
        "brandTitle: 'RescuePulse V5 Unified -- 147f Edge Survival ML, 14,993-Row Causal AIPW & Trilingual Kennel QR'",
        1,
    )
    html_out = html_out.replace(
        "brandTitle: 'RescuePulse Edge V3 -- Tri-Bahasa ML Kemandirian 147-Ciri, Kad QR Sangkar & Eskrow Klinik'",
        "brandTitle: 'RescuePulse V5 Unified -- ML 147-Ciri, Analisis Kausal AIPW 14,993 & Kad QR Sangkar'",
        1,
    )
    html_out = html_out.replace(
        "brandTitle: 'RescuePulse Edge V3 -- \\u4e09\\u8bed 147 \\u7ef4\\u4e09\\u6a21\\u578b\\u9886\\u517b\\u751f\\u5b58\\u9884\\u6d4b\\u3001\\u7b3c\\u4f4d QR \\u5361\\u4e0e\\u517d\\u533b\\u8bca\\u6240\\u6258\\u7ba1'",
        "brandTitle: 'RescuePulse V5 Unified -- \\u4e09\\u8bed 147 \\u7ef4\\u751f\\u5b58\\u9884\\u6d4b\\u300114,993 \\u56e0\\u679c AIPW \\u4e0e\\u7b3c\\u4f4d QR \\u5361'",
        1,
    )
    html_out = html_out.replace(
        "<th>RescuePulse Edge V3 (147f 3-Family On-Device)</th>",
        "<th>RescuePulse V5 Unified (147f Edge ML + 14,993 Causal)</th>",
        1,
    )
    html_out = html_out.replace(
        "* RescuePulse Edge V3 -- Zero-Cost ($0.00 / 1,000 MAU) 3-Family Distilled Survival ML,",
        "* RescuePulse V5 Unified -- Zero-Cost ($0.00 / 1,000 MAU) 147f Edge Survival ML & 14,993 Causal AIPW,",
        1,
    )

    # 3. Inject Tab 6 button right after navTab5
    tab5_btn = (
        '<button class="tab-btn" id="navTab5" data-tab="tab-fraud" type="button">'
        "5. 4-Layer CSR Anti-Fraud &amp; $0 Economics</button>"
    )
    if tab5_btn not in html_out:
        raise ValueError("Could not locate navTab5 button in base HTML")
    tab6_btn = (
        tab5_btn
        + '\n    <button class="tab-btn" id="navTab6" data-tab="tab-causal" type="button">'
        "6. Causal AIPW, CATE &amp; 14-State Equity (N=14,993)</button>"
    )
    html_out = html_out.replace(tab5_btn, tab6_btn, 1)

    # 4. Inject Tab 6 section right before </main>
    causal = unified_metrics["causal_14993"]
    aipw = causal["simpson_paradox_aipw"]
    cate = causal["cate_qini_uplift_targeting"]
    geo = causal["malaysia_14_state_geographic_equity"]
    sens = causal["parametric_donor_retention_sensitivity"]
    v3c = unified_metrics["v3_edge_core"]

    tab6_section = f"""
  <section id="tab-causal" class="tab-panel">
    <div class="grid-2" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px;">
      <div class="card">
        <h3>
          <span>Simpson&#39;s Paradox Reversal &amp; Doubly-Robust AIPW (N = 14,993 Official Rows)</span>
          <span class="badge badge-teal">0 RescuerID Overlap &middot; 5-Fold SGKF</span>
        </h3>
        <p style="font-size:0.84rem;color:#475569;margin-top:0;">
          Treatment: <strong>Vaccinated &amp; Dewormed &amp; PhotoAmt &gt;= 3</strong> ({aipw['n_treated']:,} treated vs {aipw['n_control']:,} control across 5,595 shelters).
          Outcome: <strong>Timely Adoption (&lt; 100 days)</strong>.
        </p>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin-bottom:12px;">
          <div style="background:#fee2e2;border:1px solid #fca5a5;border-radius:8px;padding:10px;">
            <div style="font-size:0.72rem;color:#991b1b;font-weight:700;">NAIVE UNADJUSTED</div>
            <div style="font-size:1.25rem;font-weight:800;color:#b91c1c;">{aipw['naive_unadjusted_diff']*100:+.2f} pp</div>
            <div style="font-size:0.72rem;color:#7f1d1d;">Simpson&#39;s Paradox bias</div>
          </div>
          <div style="background:#dcfce7;border:1px solid #86efac;border-radius:8px;padding:10px;">
            <div style="font-size:0.72rem;color:#166534;font-weight:700;">DOUBLY-ROBUST AIPW ATE</div>
            <div style="font-size:1.25rem;font-weight:800;color:#15803d;">{aipw['aipw_ate']*100:+.2f} pp</div>
            <div style="font-size:0.72rem;color:#14532d;">Clustered 95% CI [{aipw['aipw_ci95_clustered_low']*100:+.2f}, {aipw['aipw_ci95_clustered_high']*100:+.2f}]</div>
          </div>
          <div style="background:#e0f2fe;border:1px solid #7dd3fc;border-radius:8px;padding:10px;">
            <div style="font-size:0.72rem;color:#075985;font-weight:700;">LIANG-ZEGER CLUSTERED Z (G={aipw['n_rescuer_clusters']:,})</div>
            <div style="font-size:1.25rem;font-weight:800;color:#0369a1;">z = {aipw['aipw_z_clustered']:.2f}</div>
            <div style="font-size:0.72rem;color:#0c4a6e;">p = {aipw['aipw_p_clustered']:.2e} (i.i.d. z={aipw['aipw_z_stat']:.2f})</div>
          </div>
          <div style="background:#ccfbf1;border:1px solid #5eead4;border-radius:8px;padding:10px;">
            <div style="font-size:0.72rem;color:#115e59;font-weight:700;">MAX IPW SMD BALANCE</div>
            <div style="font-size:1.25rem;font-weight:800;color:#0f766e;">{aipw['max_smd_after_ipw']:.4f}</div>
            <div style="font-size:0.72rem;color:#134e4a;">from {aipw['max_smd_before_ipw']:.4f} (-{aipw['smd_reduction_pct']:.1f}%)</div>
          </div>
        </div>
        <table class="data-table">
          <thead>
            <tr><th>Confounder (13/13)</th><th>SMD Before IPW</th><th>SMD After IPW</th><th>Balance Visual</th></tr>
          </thead>
          <tbody id="v5SmdRows"></tbody>
        </table>
      </div>

      <div class="card">
        <h3>
          <span>Unbiased Observed DR (psi_i) Qini / AUUC &amp; Parametric Retention Band</span>
          <span class="badge badge-teal">Zero-Tautology Out-of-Fold DR</span>
        </h3>
        <table class="data-table" style="margin-bottom:12px;">
          <thead>
            <tr><th>OOF Policy (Evaluated on Observed DR psi_i)</th><th>Top-10%</th><th>Top-30%</th><th>AUUC</th><th>Qini vs Random</th></tr>
          </thead>
          <tbody id="v5QiniRows"></tbody>
        </table>
        <div style="background:#fef3c7;border:1px solid #fcd34d;border-radius:8px;padding:10px;margin-bottom:10px;font-size:0.80rem;color:#78350f;">
          <strong>Parametric Sensitivity Disclosure (Not Empirical Retention):</strong>
          12-month Beta-Geometric donor retention curves below are parametric Low / Base / High
          sensitivity scenarios (<code>h(m) = h0 / (1 + theta*(m-1))</code>). Prospective 12-month
          shelter cohort tracking is required for empirical calibration.
        </div>
        <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;flex-wrap:wrap;">
          <label for="v5SensSelect" style="font-size:0.82rem;font-weight:700;">Sensitivity Scenario:</label>
          <select id="v5SensSelect" style="padding:5px 8px;border-radius:6px;border:1px solid #cbd5e1;">
            <option value="conservative">Conservative Band (Slow Adoption)</option>
            <option value="base" selected>Base Band (Vet-Escrow + Named Receipts)</option>
            <option value="optimistic">Optimistic Band (High Repeat Engagement)</option>
          </select>
        </div>
        <table class="data-table">
          <thead>
            <tr><th>Fundraising Regime</th><th>Assumed h0</th><th>M12 Retention</th><th>Active Donor-Mos</th></tr>
          </thead>
          <tbody id="v5SensRows"></tbody>
        </table>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h3>
        <span>14-State Malaysia Geographic Equity &amp; Fairness Audit (N = 14,993 Official Rows)</span>
        <span class="badge badge-teal">Klang Valley {geo['klang_valley_summary']['share_pct']}% vs Non-KV {geo['non_klang_valley_summary']['share_pct']}%</span>
      </h3>
      <p style="font-size:0.83rem;color:#475569;margin-top:0;">
        Preserved V3 147f Edge Model: <strong>QWK {v3c['v3_5fold_sgkf_metrics']['qwk']:.5f}</strong> |
        <strong>Chronic 100+d AUC {v3c['v3_5fold_sgkf_metrics']['chronic_100d_roc_auc']:.5f}</strong> |
        <strong>ECE {v3c['v3_5fold_sgkf_metrics']['ece_chronic_isotonic']:.5f}</strong> |
        <strong>{v3c['model_footprint_kb']:.2f} KB</strong> |
        <strong>Py==JS max diff {v3c['py_vs_js_parity']['heldout_600_test_max_abs_diff']:.3e}</strong> |
        <strong>25/25 4-Layer Anti-Fraud</strong>.
      </p>
      <table class="data-table">
        <thead>
          <tr>
            <th>State</th><th>Region</th><th>Rescues</th><th>Share</th><th>Shelters</th>
            <th>Chronic 100+d</th><th>OOF Pred</th><th>Cal Gap</th><th>Unsterilized</th><th>Photo &lt; 3</th><th>Mean CATE</th>
          </tr>
        </thead>
        <tbody id="v5StateRows"></tbody>
      </table>
    </div>
  </section>
</main>"""

    if "</main>" not in html_out:
        raise ValueError("Could not locate </main> in base HTML")
    html_out = html_out.replace("</main>", tab6_section, 1)

    # 5. Inject clean zero-CDN inline JS rendering Tab 6 tables & interactive sensitivity switcher
    v5_payload = json.dumps(
        {
            "smd_before": aipw["smd_before_ipw"],
            "smd_after": aipw["smd_after_ipw"],
            "qini": cate["unbiased_observed_dr_qini_policies"],
            "states": geo["per_state_audit"],
            "sensitivity": sens["scenarios"],
        },
        separators=(",", ":"),
        ensure_ascii=True,
    ).replace("</", "<\\/")

    v5_js = f"""
<script id="rescuepulse-v5-causal-module">
(function () {{
  const V5 = {v5_payload};
  function esc(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }}
  const smdTb = document.getElementById('v5SmdRows');
  if (smdTb) {{
    const keys = Object.keys(V5.smd_before);
    smdTb.innerHTML = keys.map(function (k) {{
      const b = Number(V5.smd_before[k]);
      const a = Number(V5.smd_after[k]);
      const wb = Math.min(100, Math.round(b * 130));
      const wa = Math.min(100, Math.round(a * 130));
      return '<tr><td><code>' + esc(k) + '</code></td><td>' + b.toFixed(4) + '</td><td><strong>' + a.toFixed(4) + '</strong></td>' +
        '<td><div style="background:#fee2e2;height:7px;width:' + wb + 'px;border-radius:3px;margin-bottom:3px;"></div>' +
        '<div style="background:#15803d;height:7px;width:' + wa + 'px;border-radius:3px;"></div></td></tr>';
    }}).join('');
  }}
  const qiniTb = document.getElementById('v5QiniRows');
  if (qiniTb) {{
    const order = [
      ['RiskWeighted_CATE_v5', 'Risk-Weighted CATE (RescuePulse V5)'],
      ['Chronic_risk_first_oof', 'Chronic-Risk-First (OOF Survival)'],
      ['CATE_linear_oof', 'Linear-Interaction CATE (OOF)'],
      ['Uniform_random', 'Uniform Random Baseline'],
      ['Popularity_youth_first', 'Popularity / Youth-First Baseline']
    ];
    qiniTb.innerHTML = order.map(function (pair) {{
      const d = V5.qini[pair[0]];
      return '<tr><td><strong>' + esc(pair[1]) + '</strong></td><td>' + Number(d.top_10pct_dr_psi).toFixed(2) +
        '</td><td>' + Number(d.top_30pct_dr_psi).toFixed(2) + '</td><td>' + Number(d.auuc_dr_psi).toFixed(2) +
        '</td><td>' + (Number(d.qini_excess_over_random_dr_psi) >= 0 ? '+' : '') +
        Number(d.qini_excess_over_random_dr_psi).toFixed(2) + '</td></tr>';
    }}).join('');
  }}
  const stTb = document.getElementById('v5StateRows');
  if (stTb) {{
    stTb.innerHTML = V5.states.map(function (st) {{
      return '<tr><td><strong>' + esc(st.state_name) + '</strong></td><td>' + esc(st.region_group) + '</td><td>' +
        st.rescues_count + '</td><td>' + Number(st.share_of_dataset_pct).toFixed(2) + '%</td><td>' + st.unique_shelters +
        '</td><td>' + (Number(st.empirical_chronic_100d_rate) * 100).toFixed(1) + '%</td><td>' +
        (Number(st.oof_predicted_chronic_rate) * 100).toFixed(1) + '%</td><td>' +
        (Number(st.calibration_gap) >= 0 ? '+' : '') + (Number(st.calibration_gap) * 100).toFixed(1) + ' pp</td><td>' +
        (Number(st.unsterilized_rate) * 100).toFixed(1) + '%</td><td>' +
        (Number(st.low_photo_lt3_rate) * 100).toFixed(1) + '%</td><td>+' +
        (Number(st.mean_cate_uplift) * 100).toFixed(2) + ' pp</td></tr>';
    }}).join('');
  }}
  function renderSens(scKey) {{
    const tb = document.getElementById('v5SensRows');
    if (!tb || !V5.sensitivity[scKey]) return;
    const regs = V5.sensitivity[scKey].regimes;
    const names = [
      ['R0_unverified_cash', 'R0: Unverified Cash Appeal'],
      ['R1_popularity_1x', 'R1: Popularity 1:1 Match'],
      ['R2_v3_static_dp', 'R2: V3 Static Knapsack'],
      ['R3_v5_escrow_loop', 'R3: V5 Vet-Escrow + Named Receipts']
    ];
    tb.innerHTML = names.map(function (pair) {{
      const r = regs[pair[0]];
      return '<tr><td><strong>' + esc(pair[1]) + '</strong></td><td>' + Number(r.h0_assumed).toFixed(3) +
        '</td><td>' + Number(r.m12_retention_pct).toFixed(2) + '%</td><td>' +
        Number(r.expected_active_donor_months_12m).toFixed(2) + ' mo</td></tr>';
    }}).join('');
  }}
  const sel = document.getElementById('v5SensSelect');
  if (sel) {{
    sel.addEventListener('change', function () {{ renderSens(sel.value); }});
    renderSens(sel.value);
  }}
}})();
</script>
</body>"""

    if "</body>" not in html_out:
        raise ValueError("Could not locate </body> in base HTML")
    html_out = html_out.replace("</body>", v5_js, 1)

    out_web_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_web_dir / "index.html"
    hdr_path = out_web_dir / "_headers"
    noj_path = out_web_dir / ".nojekyll"

    idx_path.write_text(html_out.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    hdr_path.write_text(HEADERS_TXT, encoding="utf-8", newline="\n")
    noj_path.write_text("# Static GitHub Pages marker\n", encoding="utf-8", newline="\n")

    return {
        "index_html_bytes": idx_path.stat().st_size,
        "headers_bytes": hdr_path.stat().st_size,
        "nojekyll_bytes": noj_path.stat().st_size,
        "strict_csp_injected": CSP_META in html_out,
        "tab6_causal_injected": 'id="tab-causal"' in html_out,
    }
