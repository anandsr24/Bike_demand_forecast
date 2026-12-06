# BikeShare AI — One-Page Technical Summary

## Problem & Scope
BikeShare AI forecasts aggregate hourly system-wide bike rental demand for the next 24 hours (`00:00`–`23:00`) using the **UCI Bike Sharing hourly dataset** (`data/hour.csv`, `17,379` observed records across `17,544` hourly grid slots from `2011-01-01` to `2012-12-31`). The system answers daily volume expectations, top-3 peak hours, historical benchmark comparisons, model reasoning, explanation reliability, and operational fleet actions. *Note: This historical 2011–2012 dataset does not represent current 2026 demand.*

## Leakage-Free Forecast-Origin Architecture
- **Single Inference Interface:** `generate_24h_forecast(history_df, forecast_origin, ...)` in `src/forecasting.py` strictly filters `timestamp < forecast_origin` (`D 00:00:00`) before generating any features or predictions.
- **No Train-Serve Skew:** Training (`build_feature_matrix_over_dates`) calls the exact same origin-anchored feature builder (`build_forecast_features`) per day as live dashboard forecasting.
- **Observed-Only Missing Handling:** Genuine zero-demand rows (`is_observed == True, cnt == 0.0`) are preserved, while missing timestamps remain `NaN` (`is_observed == False`) and are never treated as zero demand by lag lookups, rolling windows, `Seasonal Naive`, `Classical Seasonal AR`, `What-If` simulations, or `28d` benchmarks.
- **Weather Policy (Approach 1) & Safe Lags:** Future target-day weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and short intraday lags (`1h–23h`) are excluded; models use `lag_24h`, `lag_48h`, `lag_168h`, `lag_336h`, cyclical calendar encodings, and pre-origin observed rolling statistics.

## Models, Tuning & Rolling Evaluation
- **Chronological Split:** Train (`2011-01-01`–`2012-11-05`, 675d), Validation (`2012-11-06`–`2012-12-03`, 28d), Holdout Test (`2012-12-04`–`2012-12-31`, 28d; `672` slots / `670` observed records).
- **11 Tuned Configurations (Validation-Only Selection):** Selected strictly via lowest chronological validation RMSE — `HistGradientBoosting` (`hgb_lr05_d4_reg`: Val RMSE `80.02`), `RandomForest` (`rf_n120_d14`: Val RMSE `83.91`), and `ClassicalSeasonalAR` (`sar_w28_ar24_reg`: Val RMSE `85.18`), alongside `SeasonalNaive` (`t - 168h` with observed fallbacks: Val RMSE `126.89`).
- **Final 28-Day Holdout Test Results (670 Observed Hours; Benchmark `28d` Mean: MAE `82.85`, RMSE `121.59`, WAPE `51.57%`):**
  - **HistGradientBoosting (Selected Best via Val RMSE):** MAE `44.85` | RMSE `74.50` | WAPE `27.92%` | Eval `8.35s`
  - **Random Forest:** MAE `46.34` | RMSE `74.80` | WAPE `28.84%` | Eval `2.91s`
  - **Classical Seasonal AR:** MAE `48.90` | RMSE `85.53` | WAPE `30.44%` | Eval `2.60s`
  - **Seasonal Naive:** MAE `62.88` | RMSE `110.18` | WAPE `39.14%` | Eval `3.41s`

## Explainable AI, Reliability Monitor & Uncertainty
- **Exact Additive Group Shapley + Reliability Monitor (`src/explainability/`):** Evaluates all $2^8 = 256$ feature-group coalitions (`Expected Baseline + Sum(Contributions) = Model Prediction`) and audits **Fidelity (`40%`)**, **Stability (`35%`)**, and **Leave-One-Out Validation Consistency (`25%`)**. Measured Validation Trust Scores (`sample_size=24`, `seed=42`, zero test leakage): `HistGradientBoosting` **`92.11 / 100`** (`5.49s`, Fidelity `96.51`, Stability `98.88`, Consistency `75.59`), `Random Forest` **`90.31 / 100`** (`8.92s`, Fidelity `96.76`, Stability `97.96`, Consistency `69.26`), while non-tabular baselines report `Insufficient evidence`. Trust Score measures explanation consistency/fidelity, **not** forecast accuracy or predictive confidence.
- **Empirical Uncertainty & OOD Flags:** 10th–90th percentile hourly and daily validation residuals (80% nominal, evaluated on matched observed hours via `matched_predicted_daily_cnt`) yield `81.19%` hourly and `85.71%` matched daily test coverage (`88.46%` on 26 complete 24h days) for `HistGradientBoosting`. Intervals reflect empirical validation error spread rather than guaranteed coverage (since validation is also shared with model selection and tuning).
- **Decision Support & What-If Simulator:** Produces system-wide staffing, peak staging, and lowest-demand maintenance recommendations plus a non-destructive what-if simulator.
