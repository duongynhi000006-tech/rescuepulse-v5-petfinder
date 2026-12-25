# RescuePulse V5 Unified -- Zero-Cost 147f Edge Survival ML, 14,993-Row Causal Fundraising & Static GitHub-Pages App

**Competition**: Kaggle Research Hackathon -- *PetFinder.my: AI Fur Good* ($50,000 USD)
**License**: `Apache-2.0`
**Runtime Economics**: `$0.0000 / 1,000` Monthly Active Users (100% client-side edge ML, zero cloud GPU, zero external CDN)

---

## 1. What RescuePulse V5 Unified Combines

RescuePulse V5 unifies the proven **V3 147-feature 3-family edge survival ML core** (`28,877` official PetFinder.my profiles, `289.16 KB`) with **full-scale causal econometrics computed across all `14,993` official `train.csv` rescues (`5,595` unique shelters, `0` `RescuerID` overlap)**, an explicitly labeled **Parametric Low / Base / High 12-month Beta-Geometric donor-retention sensitivity band**, an offline Kaggle notebook (`enable_gpu=false`, `enable_internet=false`), and a strict-CSP zero-CDN static web bundle (`web/`) ready for `$0` GitHub Pages hosting.

### A. Preserved V3 Edge Survival ML Core (`v3_core/`, `28,877` Official Profiles, `289.16 KB`)
- **5-Fold `StratifiedGroupKFold(RescuerID)` (`14,993` Train / `5,595` Shelters vs `3,972` Test / `1,518` Shelters, `0` Overlap)**:
  * **Quadratic Weighted Kappa (`QWK`)**: **`0.40327`**
  * **Chronic `100+d` Stay ROC-AUC**: **`0.77949`**
  * **Mean Horizon ROC-AUC**: **`0.72317`**
  * **Multi-Class Brier Score**: **`0.69513`**
  * **Calibrated 10-Bin ECE**: **`0.00637`**
- **Bit-Exact `Python == Browser/Node.js V8` Parity**:
  * Held-out `600`-row `test.csv` parity: **`max_abs_diff = 1.421e-14 <= 1e-12`**, **`0` class mismatches**.
  * Client-side `<canvas>` RGBA Photo Coach (`80` official rescue JPEGs distilled: `r_dark = 0.8243`, `r_warm = 0.7305`, `0/80` dHash mismatches; `75` Cloud NL Sentiment JSONs: `r_sent = 0.5055`, `r_mag = 0.7307`).
  * Trilingual Malaysian Shelter UX (`EN / BM / ZH`) with 1-click **A6 Printable Kennel QR Card** (`Python == JS` byte-exact SVG parity).
  * **4-Layer Fail-Closed CSR Anti-Fraud Shield (`25 / 25` adversarial cases passing across Python & Node.js V8, `0` parity mismatches)**: Schema validation, perceptual `dHash` Hamming `<= 6` stolen-photo detection, 3-sigma actuarial cost-inflation caps, and stateless FNV-1a Proof-of-Work anti-spam.

### B. Full-14,993 Official Train Causal Econometrics (`rescuepulse_v5/causal_14993.py`)
Computed strictly out-of-fold across **all `14,993` official `train.csv` rows** (`5,595` shelters, `0` `RescuerID` overlap in every fold `[0, 0, 0, 0, 0]`):
- **Simpson's Paradox Identification & Doubly-Robust `AIPW ATE`**:
  * Treatment `T = 1`: `Vaccinated == 1 AND Dewormed == 1 AND PhotoAmt >= 3` (`3,428` treated vs `11,565` control). Outcome `Y = 1`: Timely adoption (`AdoptionSpeed < 4`, `< 100` days).
  * **Naive Unadjusted Difference**: **`-2.36 pp`** (`-0.02360`) -- confounded by fast-adopting `0-3m` puppies/kittens too young for full preventive vet schedules (`Max SMD Before IPW = 0.6863`).
  * **Both Age Strata Flip Strictly Positive**: Puppies `0-3m` **`+3.26 pp`**, Adults `>= 4m` **`+2.35 pp`**.
  * **13-Confounder IPW Balance**: `Max SMD` reduced **`0.6863 -> 0.0560` (`-91.84%`)**, cleanly below the `0.10` balance standard across all `13/13` confounders.
  * **Cross-Fitted Doubly-Robust `AIPW ATE`**: **`+4.98 pp` (`+0.04979`)** -- strictly significant under both **Liang-Zeger `RescuerID`-clustered inference across `G = 5,595` shelters (`SE_clustered = 0.01282`, `95% CI [+2.47 pp, +7.49 pp]`, `z_clustered = 3.883`, `p_clustered = 1.03e-04`)** and i.i.d. inference (`SE = 0.00892`, `95% CI [+3.23 pp, +6.73 pp]`, `z = 5.58`, `p = 2.40e-08`), corroborated by Hajek IPW (`+4.30 pp`) and Outcome Regression (`+4.05 pp`).
- **Full-14,993 Unbiased Observed Doubly-Robust (`psi_i`) Qini / AUUC Uplift Targeting (Zero Tautology)**:
  * Policies are ranked strictly out-of-fold (`5-fold StratifiedGroupKFold(RescuerID)`) and evaluated by accumulating **unbiased cross-fitted observed AIPW pseudo-outcomes `psi_i`** (total observed DR sum = `746.44` timely adoptions, zero uplift floor):
    - **`RiskWeighted_CATE_v5` (`p_chronic_oof * cate_oof`)**: **#1 Top-10% observed DR gain = `172.66`** (`58.9x` Popularity-First `2.93`, `+46.2%` vs Chronic-Risk-First `118.08`, `+108.1%` vs Uniform Random `82.96`); **Top-30% observed DR gain = `361.57`** (**`+103.00%`** vs Popularity-First `178.11`, **`+30.19%`** vs Uniform Random `277.72`); **`AUUC = 434.50`**, **`Qini = +61.28`** (**`+101.45`** Qini gain vs Popularity-First).
    - **`Chronic_risk_first_oof` (PAVA-calibrated OOF Chronic Risk)**: Top-10% `118.08`, Top-30% `369.30`, Top-50% `511.51`, **#1 full-curve `AUUC = 458.70` / `Qini = +85.48`**.
    - **`CATE_linear_oof`**: Top-10% `111.31`, Top-30% `244.68`, `AUUC = 424.12`, `Qini = +50.89`.
    - **`Uniform_random`**: Top-10% `82.96`, Top-30% `277.72`, `AUUC = 387.57`, `Qini = +14.35`.
    - **`Popularity_youth_first`**: Top-10% `2.93`, Top-30% `178.11`, `AUUC = 333.06`, **`Qini = -40.17`** (strictly negative Qini).
  * **Expected CATE Policy Projection (`0/1` Fair-Shelter DP Knapsack, `Max 2 / Shelter`, Model-Projected Simulation)**: Reported separately from unbiased observed `psi_i` Qini -- at `RM 1,000`, funds `35` rescues across `34` shelters and `8` Malaysian states (`3.23` projected incremental adoptions, `300.27` kennel-days saved vs Popularity-First `0.23` / `17.93`); at `RM 5,000`, funds `123` rescues across `120` shelters and `10` states (`11.48` projected incremental adoptions, `1,062.12` kennel-days saved).
- **14-State Malaysia Geographic Equity Audit (`N = 14,993`)**:
  * **Klang Valley (`Selangor + Kuala Lumpur`)**: `12,559` rescues (`83.77%`), `26.63%` chronic `100+d` rate, `+3.97 pp` mean CATE.
  * **Non-Klang Valley (`12` underserved states: Penang, Johor, Perak, Negeri Sembilan, Melaka, Kedah, Pahang, Terengganu, Sabah, Kelantan, Sarawak, Labuan)**: `2,434` rescues (`16.23%`), **`35.05%` chronic `100+d` rate (`+8.42 pp` higher abandonment burden)** and higher **`+4.47 pp` mean CATE** -- justifying the `Max 2 / Shelter` regional fairness constraint.

### C. Explicit Parametric Sensitivity Disclosure (12-Month Beta-Geometric Donor Retention)
Because the public PetFinder.my dataset contains adoption profiles rather than longitudinal donor payment logs, the 12-month Shifted Beta-Geometric retention model (`h(m) = h0 / (1 + theta*(m-1))`) is explicitly framed as a **Parametric Low / Base / High Sensitivity Band** (`is_empirical_cohort_measurement = false`):
- **RescuePulse V5 Vet-Escrow + Named Milestone Receipts Month-12 Retention Band**: Conservative **`42.09%`** | Base **`52.52%`** | Optimistic **`61.19%`** (requiring prospective 12-month shelter cohort tracking for empirical calibration).

---

## 2. Repository Structure & Offline Reproduction

```text
.
|-- artifacts/rescuepulse_v5_unified_metrics.json  # Frozen unified V3+V5 JSON source of truth
|-- web/{index.html, _headers, .nojekyll}          # Strict-CSP zero-CDN 6-tab static web app ($0 GitHub Pages)
|-- rescuepulse_v5_offline_notebook.ipynb          # Offline Kaggle notebook (enable_gpu=false, enable_internet=false)
|-- kernel-metadata.json                           # Kaggle notebook metadata
|-- rescuepulse_v5/                                # Modular V5 causal, parity, webapp & notebook builders
|-- v3_core/                                       # Preserved V3 147f edge model, JS engine & 600-pet cohort
|-- rescuepulse_v5_cli.py                          # Fail-closed verification & build CLI
|-- test_rescuepulse_v5.py                         # Airgapped unit, parity, CSP & fail-closed test suite
`-- SHA256SUMS.txt / LICENSE
```

```bash
# 1. Verify pinned unified metrics, V3 147f Py==JS parity & 25/25 anti-fraud (read-only)
python3 -O -B -W error rescuepulse_v5_cli.py --verify-pinned

# 2. Run full airgapped test suite (includes node --check on web/index.html)
python3 -O -B -W error -m unittest -v test_rescuepulse_v5.py

# 3. Re-compute all 14,993 official train rows from Kaggle dataset directory
python3 -O -B -W error rescuepulse_v5_cli.py --run-full-14993-audit \
  --data-dir /path/to/petfinder-ai-fur-good --out-metrics /tmp/rp5_metrics.json
```
