# BikeShare AI — Final Technical & Quality Audit

**Audit Date:** 2026-12-06 (UTC)  
**Artifact Version:** `2.0.0`  
**Dataset Scope Notice:** Evaluated on the historical UCI Bike Sharing hourly dataset (`2011-01-01` to `2012-12-31`). These historical 2011–2012 patterns do **not** represent current 2026 demand.

---

## Summary Verification Results

- **Static Quality Check (`python -m compileall -q src app.py`):** Exited `0`
- **Automated Test Suite (`python -m pytest tests/ -v`):** **`39` passed, `0` failed, `0` skipped** (`16.14s`) across 11 test modules (including 28 artifact-free unit/synthetic tests and 11 artifact-backed integration tests).
- **Explanation Fidelity Mathematical Correction (`src/explainability/fidelity.py`):**
  - Replaced invalid single-group-vs-total-prediction comparison (`|actual_delta - group_expl_delta|`) with exact Shapley efficiency reconciliation comparing `actual_delta` against `sum(pert_vec[g] - orig_vec[g] for g in groups)`.
  - Preserved single-group delta shifts strictly as separate diagnostic metadata (`mean_single_group_diagnostic_diff`) and prevented zero-delta division errors via `scale_floor >= 25.0`.
  - Feature-level fidelity (`feature_fidelity`) and overall Fidelity Score (`0.40 * additive_efficiency + 0.60 * behavioral_directional_alignment`) clearly document that `directional_agreement_rate` drives the 60% behavioral responsiveness term.
- **What-If Simulator, Holiday Inference & Core Safety (`src/forecasting.py`, `src/explainability/core.py`, `app.py`):**
  - Fixed `simulate_what_if_forecast(..., holiday_dates=None)` to infer observed/extended holidays cleanly via `extract_observed_holidays(...)` instead of setting `set()`.
  - Disabled `day_type_override` for `seasonal_naive` in UI and raised explicit `ValueError` in backend (eliminating a misleading no-op control).
  - Moved What-If evaluation in `app.py` ahead of KPIs, hourly chart, and daily explanation using an `on_click` reset callback so chart overlays and scenario resets synchronize immediately on the same rerun.
  - Handled zero/unavailable comparable baselines cleanly in `explain_daily_demand()` and empty historical hour slices cleanly in `extract_top_peak_hours()`.
- **Missing-Observation Handling & Matched Daily Intervals:**
  - Unobserved slots (`2012-12-24 04:00`, `2012-12-25 03:00`) remain `NaN` (`is_observed == False`), excluded from accuracy scoring, lag/rolling calculations, coverage denominators, and plotted as gaps (`connectgaps=False`) in charts and `NaN` in CSV exports.
  - Genuine zero-demand records (`is_observed == True, cnt == 0.0`) remain `0.0`.
  - Daily coverage compares `actual_daily_cnt` strictly against matched observed-hour intervals (`matched_daily_interval_low/high` from `matched_predicted_daily_cnt`).
- **Model Comparison & Validation-Only Selection (Holdout Test `2012-12-04`–`2012-12-31`, 670 Observed Hours):**
  - **HistGradientBoosting (Selected Best via Val RMSE `80.02`):** Test MAE `44.85`, Test RMSE `74.50`, Test WAPE `27.92%`, Hourly Cov `81.19%` (`width 151.1`), Matched Daily Cov `85.71%` (`88.46%` on 26 complete 24h days, `width 2,668.8`), Eval `8.348s`
  - **Random Forest (Val RMSE `83.91`):** Test MAE `46.34`, Test RMSE `74.80`, Test WAPE `28.84%`, Hourly Cov `79.10%`, Matched Daily Cov `75.00%`, Eval `2.910s`
  - **Classical Seasonal AR (Val RMSE `85.18`):** Test MAE `48.90`, Test RMSE `85.53`, Test WAPE `30.44%`, Hourly Cov `79.10%`, Matched Daily Cov `71.43%`, Eval `2.604s`
  - **Seasonal Naive (Val RMSE `126.89`):** Test MAE `62.88`, Test RMSE `110.18`, Test WAPE `39.14%`, Hourly Cov `84.93%`, Matched Daily Cov `82.14%`, Eval `3.408s`
  - **Simple 28d Hourly Mean Benchmark:** Test MAE `82.85`, Test RMSE `121.59`, Test WAPE `51.57%` (`0.523s`)
  *(Note: Random Forest and Classical Seasonal AR achieve faster CPU runtimes than HistGradientBoosting.)*
- **Updated Explanation Reliability Monitor Scores (Validation `2012-11-06`–`2012-12-03`, `sample_size=24`, `n_bg=10`, `seed=42`):**
  - `HistGradientBoosting (ml_hgb)`: **Trust Score `92.09 / 100`** (`High explanation reliability`) | Fidelity `96.47` | Stability `98.88` | Leave-One-Out Consistency `75.59` | Runtime `5.66s`
  - `Random Forest (ml_rf)`: **Trust Score `90.33 / 100`** (`High explanation reliability`) | Fidelity `96.82` | Stability `97.96` | Leave-One-Out Consistency `69.26` | Runtime `9.08s`
  - `Classical Seasonal AR` & `Seasonal Naive`: `Insufficient evidence`

---

## Verification Matrix (Post-Refactor Status)

| Check Category | Verification Method | Result |
|---|---|---|
| Automated Unit & Integration Suite | `python -m pytest tests/ -v` (`39` tests) | **PASS** (39 passed, 0 failed) |
| Static Compilation | `python -m compileall -q src app.py` | **PASS** (exit `0`) |
| Local Two-Tab Streamlit UI (`Forecast & Daily Plan` + `Model Performance & Validation`) | Live `streamlit run app.py` (`/_stcore/health -> 200:ok`, `/ -> 200`) + `AppTest` checks | **PASS** |
| Docker Container Build & Live Probe | `docker compose build` + `docker compose up -d` + health check + `docker compose down` | **PASS** (`Up (healthy)`, `/_stcore/health -> ok`, `/ -> 200`) |
| Public Streamlit Community Cloud Hosting | Push GitHub repo + deploy `app.py` via `share.streamlit.io` | **NOT VERIFIED** (manual user step) |

---

## Remaining Limitations

1. **Git CLI Absent Locally:** `git` is not installed in PATH on this machine, so committing and pushing to GitHub require running the provided PowerShell commands after installing Git.
2. **Historical Aggregate Dataset:** UCI `hour.csv` captures 2011–2012 aggregate Washington, D.C. rentals only (no station inventories, dock capacities, geographic coordinates, or 2026 patterns).
3. **Excluded Future Weather & Limited Holidays:** Target-day weather is unknown at forecast origin and excluded; holdout test contains only 23 observed holiday hours.
4. **Empirical Intervals & Reliability Scope:** 80% empirical validation intervals are not guaranteed future coverage probabilities, and Explanation Trust Scores evaluate attribution reliability rather than predictive accuracy.
