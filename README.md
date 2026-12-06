# BikeShare AI — 24-Hour Demand Forecasting System

## 1. Project Overview

BikeShare AI is an end-to-end, leakage-safe machine learning and time-series forecasting platform built on the **UCI Bike Sharing hourly dataset** (`data/hour.csv`). It predicts hourly system-wide bike rental demand for the next 24 hours from a strict midnight forecast origin, evaluates four forecasting approaches across a rolling 28-day chronological test window, delivers exact additive Explainable AI with live perturbation fidelity checks, quantifies empirical uncertainty separately from out-of-distribution warnings, and provides an interactive 5-section Streamlit + Plotly dashboard ready for Docker, CI/CD, and Streamlit Community Cloud.

---

## 2. Problem Statement

Bike-sharing operators require reliable next-day hourly demand forecasts to plan fleet staging, shift staffing, and preventive maintenance windows. The application answers five core operational questions:

1. **How many bikes are likely to be rented tomorrow?** (24-hour trajectory + daily sum)
2. **Which hours will experience the highest demand?** (Top 3 predicted peak hours)
3. **How does predicted demand compare with a comparable historical day?** (Same weekday 7 days prior or 28-day same day-type average)
4. **Why is the model predicting this demand?** (Model-specific local & global explanations + live fidelity check)
5. **What operational action should an operator consider?** (Measurable system-wide guidance + interactive what-if scenario simulator)

---

## 3. Architecture Diagram

See [ARCHITECTURE.md](ARCHITECTURE.md) for the detailed breakdown.

```mermaid
flowchart LR
    A["UCI hour.csv (17,379 rows)"] --> B["Hourly Grid & Chronological Splits"]
    B --> C["Origin-Safe Features (t < 00:00)"]
    C --> D["Validation Tuning (11 Configs) & Artifact Saving"]
    D --> E["4 Models: HGB | RF | Classical SAR | Seasonal Naive"]
    E --> F["Rolling 28-Day Evaluation & Breakdowns"]
    E --> G["Shapley XAI, Fidelity Check & Uncertainty"]
    F --> H["5-Section Streamlit + Plotly Dashboard"]
    G --> H
```

---

## 4. Dataset Description & Data Limitations

- **Source:** UCI Machine Learning Repository — Bike Sharing Dataset (`data/hour.csv`)
- **Coverage:** `2011-01-01` to `2012-12-31` (`731` unique days, `17,379` raw hourly records)
- **Continuous Hourly Grid:** Preprocessed onto `17,544` (`731 × 24`) continuous hourly slots (`is_observed` marks real UCI records; `165` omitted zero-rental/outage hours such as 3–4 AM gaps and Hurricane Sandy on `2012-10-29` are kept transparent and excluded from accuracy scoring).
- **Evaluation Scope Note:** In the final 28-day test window (`2012-12-04` to `2012-12-31`), `672` hourly predictions (`28 × 24`) are scored strictly against the `670` observed records (`2012-12-24 04:00` and `2012-12-25 03:00` were unrecorded in `hour.csv`).
- **Key Limitations:**
  - **Historical Era:** This dataset captures 2011–2012 Washington, D.C. Capital Bikeshare demand and **does not represent current 2026 demand**.
  - **Aggregate System Level Only:** No station IDs or dock-level inventories exist in `hour.csv`, so operator guidance remains strictly system-wide.
  - **No Future Weather Inputs:** Actual next-day weather is unavailable at forecast origin and excluded.

---

## 5. Model Descriptions

1. **HistGradientBoosting (`ml_hgb`):** Tuned gradient-boosted decision trees (`HistGradientBoostingRegressor`) over 24 origin-safe calendar, cyclical, lag, and rolling demand features.
2. **Random Forest (`ml_rf`):** Tuned bagged decision-tree ensemble (`RandomForestRegressor`) trained on the identical 24 origin-safe features.
3. **Classical Seasonal AR (`classical_sar`):** Trailing `(hr, workingday)` seasonal decomposition + Ridge-regularized autoregressive `AR(24)` + `24h`-lag residual model rolled forward recursively across 24 hours. During `fit()`, grouping by `(hr, workingday)` and applying a trailing `28`-occurrence rolling mean averages the last `28` *observed occurrences* of that slot (~40 calendar days for weekdays; ~98 calendar days for weekends/holidays), while during `predict_24h()` it uses the trailing `28` calendar days of observed counts prior to `forecast_origin` and treats unobserved slots neutrally (`0.0` anomaly instead of `-seasonal`). Chosen as a fast, deterministic CPU-friendly classical alternative to full MLE `SARIMAX(s=24, 168)`.
4. **Seasonal Naive (`seasonal_naive`):** Copies observed demand from 7 days prior (`t - 168h`) with a deterministic fallback chain (`t - 336h` → most recent observed same hour & day-type → historical hour mean) for omitted UCI hours.

---

## 6. Forecasting Methodology & Leakage Prevention

- **Single Reusable Interface:** `generate_24h_forecast(history_df, forecast_origin, ...)` in `src/forecasting.py` strictly filters `timestamp < forecast_origin` (`D 00:00:00`) before feature computation or inference.
- **No Train-Serve Skew:** Training (`build_feature_matrix_over_dates`) invokes the exact same `build_forecast_features` function per day as live dashboard forecasting.
- **Weather Policy (Approach 1):** `temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, and target-day `cnt` are excluded from all forecast inputs.
- **Safe Lags:** Intraday lags (`1h–23h`) are omitted because they are unavailable at `00:00` for later hours of day $D$. Features use `lag_24h`, `lag_48h`, `lag_168h`, `lag_336h`, rolling `same_hour_*` / `origin_last_*` windows, and cyclical calendar encodings.
- **Adversarial Verification:** `tests/test_leakage.py` corrupts all rows `>= forecast_origin` with `cnt = 999999` and asserts identical 24-hour predictions across all four models.

---

## 7. Hyperparameter Tuning (Validation-Only)

Chronological splits (`random_seed = 42`, `artifact_version = 2.0.0`):
- **Train:** `2011-01-01` to `2012-11-05` (`675` days)
- **Validation:** `2012-11-06` to `2012-12-03` (`28` days) — used exclusively for tuning 11 candidate configurations (`outputs/tuning_results.csv`), computing global permutation importance, and calibrating empirical residual quantiles
- **Holdout Test:** `2012-12-04` to `2012-12-31` (`28` days) — touched only once for final evaluation

Selected configurations:
- `ml_hgb`: `hgb_lr05_d4_reg` (`learning_rate=0.05, max_iter=400, max_depth=4, max_leaf_nodes=15, l2_regularization=1.0`) — Val RMSE `80.02`
- `ml_rf`: `rf_n120_d14` (`n_estimators=120, max_depth=14, min_samples_leaf=3`) — Val RMSE `83.91`
- `classical_sar`: `sar_w28_ar24_reg` (`seasonal_window_days=28, ar_order=24, ar_alpha=50.0`) — Val RMSE `85.18`

---

## 8. Evaluation Results (Rolling 28-Day Test Set)

See [MODEL_COMPARISON.md](MODEL_COMPARISON.md) for segmented Weekday/Weekend/Holiday and hourly breakdowns.

| Model | Val MAE | Val RMSE | Test MAE | Test RMSE | Test WAPE | Eval Runtime (s) | Selected Best |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **HistGradientBoosting (ML)** | **50.85** | **80.02** | **44.85** | **74.50** | **27.92%** | 8.348 | **Yes** |
| Random Forest (ML) | 51.78 | 83.91 | 46.34 | 74.80 | 28.84% | 2.910 | No |
| Classical Seasonal AR | 51.65 | 85.18 | 48.90 | 85.53 | 30.44% | **2.604** | No |
| Seasonal Naive (Prev Week) | 80.53 | 126.89 | 62.88 | 110.18 | 39.14% | 3.408 | No |
| *28d Hourly Mean (Benchmark)* | — | — | *82.85* | *121.59* | *51.57%* | *0.523* | — |

---

## 9. Explainability Methodology

- **Exact 8-Group Interventional Shapley (`ml_hgb`, `ml_rf`):** Evaluates all $2^8 = 256$ feature-group coalitions against a pre-test background sample (`models/ml_background_sample.csv`) for any selected hour (`00:00–23:00`), achieving exact additive reconciliation (`baseline + sum(contributions) == prediction`) with zero `shap`/`numba` compatibility issues.
- **Global Feature Importance:** Validation-set permutation importance (`models/global_feature_importance.csv`) ranks `same_hour_daytype_28d_mean`, `lag_336h`, `lag_168h`, and `lag_24h` as top drivers.
- **Seasonal Naive & Classical SAR:** Explain predictions via exact copied prior-week timestamps or additive `Seasonal Baseline + AR(12) Momentum` decomposition.
- **Explanation Fidelity Validation:** Live perturbation experiments shift cited historical inputs upward while holding calendar fixed and verify the active model moves in the claimed direction.

### Explanation Reliability Monitor (`src/explainability/`)

- **What It Does & Why It Is Useful:** Rather than blindly displaying feature importances, the **Explanation Reliability Monitor** (Tab 3 in `app.py`) audits whether the model's explanations are faithful to actual model behavior, stable under realistic small input jitter, and consistent across comparable held-out validation hours (`2012-11-06` to `2012-12-03`).
- **Composite Explanation Trust Score Formula:**
  $$\text{Explanation Trust Score} = 0.40 \times \text{Fidelity} + 0.35 \times \text{Stability} + 0.25 \times \text{Validation Consistency}$$
  Operational display categories: `85–100` High, `70–84` Good, `50–69` Moderate, `<50` Low (`Insufficient evidence` when a model lacks tabular feature attributions, such as `Seasonal Naive` or `Classical Seasonal AR`).
- **Three Component Definitions (0–100 scale):**
  1. **Explanation Fidelity (`src/explainability/fidelity.py`):** Combines additive Shapley efficiency reconciliation (`Prediction` vs `Baseline + Sum`) with single-group diagnostic perturbations comparing actual model prediction changes against the perturbed group's contribution shift.
  2. **Explanation Stability (`src/explainability/stability.py`):** Applies 3 realistic `±3%` bounded perturbations on continuous pre-origin demand features (preserving cyclical geometry and valid bounds) and measures mean cosine similarity between original and perturbed 8-group Shapley vectors.
  3. **Validation Consistency (`src/explainability/consistency.py`):** Groups held-out validation observations into comparable `(time_regime, weekday/weekend)` cohorts (excluding degenerate zero-attribution cohorts) and measures leave-one-out within-cohort cosine similarity against peer Shapley vectors.
- **Measured Validation Reliability (`sample_size=24` stratified, `264` perturbation tests, `seed=42`, zero test-set leakage):**
  - `HistGradientBoosting (ml_hgb)`: **Trust Score `92.11 / 100`** (`High explanation reliability`) — Fidelity `96.51`, Stability `98.88`, Consistency `75.59` (`5.49s`)
  - `Random Forest (ml_rf)`: **Trust Score `90.31 / 100`** (`High explanation reliability`) — Fidelity `96.76`, Stability `97.96`, Consistency `69.26` (`8.92s`)
  - `Classical Seasonal AR` & `Seasonal Naive`: `Insufficient evidence` (no manufactured score)
- **Interactive Perturbation Demonstration ("Test How Much You Can Trust This Explanation"):** Inside Tab 3, users select any forecast hour (`00:00–23:00`), view the original prediction and top 3 explanatory feature groups, perturb either numeric demand signals (via bounded sliders) or categorical inputs (`holiday`, `is_weekend`, `mnth` via selectors with automatic cyclical/workingday synchronization) on a temporary input copy, and inspect the recalculated prediction, contribution delta, and explanation cosine similarity.
- **Important Limitations:** The Explanation Trust Score evaluates explanation reliability—it is **not** forecast accuracy, the probability that a prediction is true, or a causal confidence score. Interactive perturbation operates on a temporary input copy as a diagnostic check, not a real-world causal simulation.
- **How to Run:** Launch `streamlit run app.py` and open **3. Explanation Reliability Monitor**, or inspect programmatically via `compute_explanation_reliability_report(...)` in `src/explainability/reliability.py`.

---

## 10. Uncertainty Methodology

- **Empirical Residual Intervals:** 10th and 90th percentile hourly and daily residuals (`80%` nominal) estimated strictly on the 28-day validation window (`models/uncertainty_stats.json`).
- **Measured Coverage & Width:** For `HistGradientBoosting`, empirical 80% hourly coverage is `78.5%` (validation) and `81.2%` (test, mean width `151.1` bikes/hr); daily coverage is `78.6%` (validation) and `85.7%` (test across all 28 days on matched observed hours; `88.5%` on the 26 complete 24-hour days; mean width `2,668.8` bikes/day). Full 24-hour forecast totals are preserved for operational display (`predicted_daily_cnt`), while coverage compares `actual_daily_cnt` strictly against matched observed-hour intervals (`matched_daily_interval_low/high`).
- **Honest Caveat:** Intervals reflect empirical validation residual spread rather than calibrated predictive confidence and are not guaranteed to achieve 80% coverage on future periods (especially because the 28-day validation window is shared with model selection/tuning, or under rare holidays and weather shocks). Out-of-distribution warnings (holidays, extreme 24h regimes, missing logs) are surfaced separately.

---

## 11. Installation & Local Execution

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Train, tune, calibrate uncertainty, and compute global feature importance
python -m src.train

# Run rolling 28-day evaluation and generate breakdown CSVs
python -m src.evaluation

# Run fast synthetic & unit tests without requiring pre-generated artifacts
pytest -m "not integration" -v

# Run full automated test suite (unit + saved-artifact integration tests)
pytest -v

# Launch 6-section Streamlit dashboard
streamlit run app.py
```

---

## 12. Docker Execution

```bash
docker build -t bikeshare-ai .
docker compose up --build -d
docker compose ps
docker compose logs
# Open http://localhost:8501
```

---

## 13. Deployment & CI/CD Instructions

- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically runs `python -m compileall` and `pytest -v` on Python 3.11 for pushes and pull requests.
- **Streamlit Community Cloud (Free Hosting):** Push this repo to GitHub, open [share.streamlit.io](https://share.streamlit.io), select the repository, choose `app.py`, and deploy.
- **Google Cloud Run (Optional):** `Dockerfile` honors `$PORT` (`8501` locally, `8080` on Cloud Run) and binds `0.0.0.0`. Note that Cloud Run free-tier usage is not guaranteed to cost zero if quotas are exceeded.

---

## 14. Screenshots

*Placeholders for submission screenshots:*
- `[Screenshot 1: Overview — 24h Forecast, What-If Simulator, Peak Hours & Operator Actions]`
- `[Screenshot 2: Explainable AI — Additive Shapley Attribution, Global Importance & Fidelity Check]`
- `[Screenshot 3: Explanation Reliability Monitor — Composite Trust Score (92.1/100), Radar Breakdown, Feature Reliability & Interactive Perturbation Lab]`
- `[Screenshot 4: Model Lab — Validation vs. Test Comparison & Accuracy/Runtime Trade-Off]`
- `[Screenshot 5: Demand Insights — Hourly Heatmap, Weekday/Weekend, Monthly & Trend Charts]`
- `[Screenshot 6: Model Reliability — 28-Day Daily Backtest, Residuals, Hourly Error Heatmap & Coverage]`

---

## 15. Future Improvements

- Integrate forecasted numerical weather predictions (e.g., next-day temperature and precipitation forecasts available at `00:00` origin) when deploying on live modern feeds.
- Extend pipeline to station-level / zone-level rebalancing once station inventory telemetry is available.
- Add conformal prediction recalibration over sliding validation windows for tighter adaptive intervals.
