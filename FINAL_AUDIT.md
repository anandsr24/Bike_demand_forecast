# BikeShare AI — Final Technical & Quality Audit

**Audit Date:** 2026-12-06 (UTC)  
**Artifact Version:** `2.0.0`  
**Dataset Scope Notice:** Evaluated on the historical UCI Bike Sharing hourly dataset (`2011-01-01` to `2012-12-31`). These historical 2011–2012 patterns do **not** represent current 2026 demand.

---

## Summary Verification Results

- **Automated Test Suite (`python -m pytest tests/ -v`):** `36` collected, **`36` passed**, **`0` failed** (`13.47s`), including `25` artifact-free unit/synthetic tests (`python -m pytest tests/ -m "not integration" -v`: **`25` passed** in `3.60s`) and `11` artifact-backed integration tests.
- **Static Quality Check (`python -m compileall -q app.py src tests`):** Exited `0`
- **Explainability Validation, Fidelity & Perturbation Hardening Verified:**
  - `src/explainability/consistency.py`: Validates positive hyperparameters, required `hr`/`is_weekend` columns, integer `[0, 23]` hours, finite `base_vectors`, excludes degenerate zero-attribution cohorts (never awarding `100.0`), and uses leave-one-out cohort centroids via batched Shapley evaluation (`compute_ml_shapley_batch`).
  - `src/explainability/fidelity.py`: Perturbs `same_hour_daytype_28d_std` consistently within `Historical Same-Hour Pattern` and removes dead unimported `_shapley_vector` helper.
  - `src/explainability/perturbation.py`: Validates `feature_name`, non-empty row, and `FEATURE_COLUMNS` upfront (`ValueError` on missing columns), and reports computed cosine similarity rather than assuming similarity stayed high when prediction delta `< 1.0`.
- **Missing-Observation Handling Fix Verified:**
  - Unobserved timestamps in `preprocess_hourly_data` remain `NaN` (`is_observed == False`) instead of `0.0`, while genuine zero-demand rows (`is_observed == True, cnt == 0.0`) are preserved.
  - Exact lag lookups, rolling windows, `SeasonalNaiveForecaster`, `ClassicalSeasonalARForecaster`, simple `28d` benchmark, and `simulate_what_if_forecast` all operate strictly on genuinely observed history.
  - `ClassicalSeasonalARForecaster` treats unobserved residual slots neutrally (`0.0` anomaly) rather than `-seasonal` spikes, and its `(hr, workingday)` rolling window semantics are documented.
- **Daily Prediction Interval & Model Selection Wording Verified:**
  - `outputs/daily_predictions.csv` keeps `predicted_daily_cnt` (full 24h forecast total for display) and computes `in_daily_band` strictly comparing `actual_daily_cnt` against `[matched_daily_interval_low, matched_daily_interval_high]` derived from `matched_predicted_daily_cnt` (observed hours only).
  - `outputs/evaluation_summary.json` states: *"Selected based on the lowest chronological validation RMSE. Final test metrics are reported separately and were not used for model selection."*
- **Updated Model Metrics (Final 28-Day Holdout Test: `2012-12-04` to `2012-12-31`, `672` slots / `670` observed records):**
  - **HistGradientBoosting (Selected Best via Val RMSE `80.02`):** Test MAE `44.85`, Test RMSE `74.50`, Test WAPE `27.92%`, Hourly Cov `81.19%` (`width 151.1`), Matched Daily Cov `85.71%` (`88.46%` on 26 complete 24h days, `width 2,668.8`), Eval `8.35s`
  - **Random Forest (Val RMSE `83.91`):** Test MAE `46.34`, Test RMSE `74.80`, Test WAPE `28.84%`, Hourly Cov `79.10%`, Matched Daily Cov `75.00%`, Eval `2.91s`
  - **Classical Seasonal AR (Val RMSE `85.18`):** Test MAE `48.90`, Test RMSE `85.53`, Test WAPE `30.44%`, Hourly Cov `79.10%`, Matched Daily Cov `71.43%`, Eval `2.60s`
  - **Seasonal Naive (Val RMSE `126.89`):** Test MAE `62.88`, Test RMSE `110.18`, Test WAPE `39.14%`, Hourly Cov `84.93%`, Matched Daily Cov `82.14%`, Eval `3.41s`
  - **Simple 28d Hourly Mean Benchmark:** Test MAE `82.85`, Test RMSE `121.59`, Test WAPE `51.57%`
- **Actual Explanation Reliability Monitor Scores (Validation `2012-11-06`–`2012-12-03`, `sample_size=24`, `264` perturbation tests, `seed=42`, Leave-One-Out Cohort Centroids):**
  - `HistGradientBoosting (ml_hgb)`: **Trust Score `92.11 / 100`** (`High explanation reliability`) | Fidelity `96.51` | Stability `98.88` | Validation Consistency `75.59` | Runtime `5.49s`
  - `Random Forest (ml_rf)`: **Trust Score `90.31 / 100`** (`High explanation reliability`) | Fidelity `96.76` | Stability `97.96` | Validation Consistency `69.26` | Runtime `8.92s`
  - `Classical Seasonal AR` & `Seasonal Naive`: `Insufficient evidence`
- **Docker & Deployment Verification:**
  - `docker compose build` exited `0`, `docker compose up -d` reached `bikeshare-ai Up 7 seconds (healthy)`, verified `http://localhost:8501/_stcore/health -> 200 ok` and `http://localhost:8501/ -> 200`, followed by clean `docker compose down`.
  - Public Streamlit Community Cloud deployment **NOT VERIFIED** (requires user GitHub push and Streamlit Cloud connect).

---

## Requirement Audit Table

| Requirement | Implementation | Test | Result |
|---|---|---|---|
| Missing-observation handling & genuine zeros | `preprocess_hourly_data` (`NaN` unobserved, `0.0` preserved), `_observed_history_mask` across features/models/what-if | `tests/test_missing_observations.py` (7 tests incl. blank day & boundaries) | PASS |
| Chronological split & future target independence | `get_chronological_splits`, `build_forecast_features`, `generate_24h_forecast` | `tests/test_data.py`, `tests/test_leakage.py`, `tests/test_missing_observations.py` | PASS |
| Matched daily interval coverage & display total | `evaluate_daily_interval_coverage` helper + `matched_predicted_daily_cnt` / `matched_daily_interval_*` + `predicted_daily_cnt` in `src/evaluation.py` & `app.py` | `tests/test_forecasting.py`, `tests/test_missing_observations.py` (incl. 24h, 23h, 16h, 0h days) | PASS |
| Validation-only model selection & wording | `val_rmse` selection + exact `evaluation_summary.json` rationale | `tests/test_missing_observations.py`, `tests/test_forecasting.py` | PASS |
| Four models & Classical SAR window docs | `ml_hgb`, `ml_rf`, `classical_sar` (neutral residuals, documented rolling window), `seasonal_naive` | `tests/test_forecasting.py`, `tests/test_missing_observations.py` | PASS |
| Explanation Reliability Monitor (3 dims + Perturbation Lab) | `src/explainability/{fidelity,stability,consistency,perturbation,reliability}.py` + Tab 3 in `app.py` | `tests/test_explanation_{fidelity,stability,perturbation,reliability}.py` (13 tests incl. LOO & zero-cohort guards) | PASS |
| 6-section Streamlit + Plotly dashboard | `app.py` (`@st.cache_resource` & `@st.cache_data`) | `tests/test_forecasting.py`, `tests/test_explanation_reliability.py` | PASS |
| Docker build & live startup | `Dockerfile`, `docker-compose.yml`, `.dockerignore` | `tests/test_docker.py`, `docker compose build`, `docker compose up -d`, `http://localhost:8501/_stcore/health -> 200 ok`, `docker compose down` | PASS |
| Public Streamlit Community Cloud deployment | `app.py`, pinned `requirements.txt`, relative paths | Awaits user GitHub push and Streamlit Cloud authorization | NOT VERIFIED |

---

## Remaining Limitations

1. **Git CLI Execution:** `git` executable is absent in PATH in this environment, so `git add` / `git commit` / `git push` are provided for local terminal execution.
2. **Historical Dataset Scope:** UCI `hour.csv` covers 2011–2012 aggregate rentals in Washington, D.C. (no station-level inventory and no 2026 demand patterns).
3. **Reliability Monitor Model Scope:** Feature-attribution reliability scoring applies to tabular ML ensembles (`HistGradientBoosting`, `Random Forest`) and explicitly reports `Insufficient evidence` for non-tabular baselines (`Classical Seasonal AR`, `Seasonal Naive`).
4. **Unmodeled Same-Day Weather:** Future target-day weather is excluded at forecast origin; sudden storms or heatwaves cannot be predicted in advance.
