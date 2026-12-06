# BikeShare AI — Model Comparison Summary

## Evaluation Protocol

- **Chronological Split:**
  - Training: `2011-01-01` to `2012-11-05` (675 days; 28-day lag warmup)
  - Validation: `2012-11-06` to `2012-12-03` (28 days) — used exclusively for hyperparameter tuning, model selection, permutation importance, and residual uncertainty estimation
  - Holdout Test: `2012-12-04` to `2012-12-31` (28 days, 672 forecast slots, 670 observed hours in `hour.csv`; missing hours `2012-12-24 04:00` and `2012-12-25 03:00` are excluded from ground-truth scoring and never treated as zero demand)
- **Model Selection Rule:** Selected based on the lowest chronological validation RMSE (`ml_hgb`, Validation RMSE `80.02`). Final test metrics are reported separately and were not used for model selection.

## Validation vs. Final 28-Day Test Metrics

| Model | Val MAE | Val RMSE | Val WAPE | Test MAE | Test RMSE | Test WAPE | Eval Runtime (s) | Selected Best |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **HistGradientBoosting (ML)** | **50.85** | **80.02** | **24.09%** | **44.85** | **74.50** | **27.92%** | 8.348 | **Yes** |
| Random Forest (ML) | 51.78 | 83.91 | 24.54% | 46.34 | 74.80 | 28.84% | 2.910 | No |
| Classical Seasonal AR (Time-Series) | 51.65 | 85.18 | 24.47% | 48.90 | 85.53 | 30.44% | **2.604** | No |
| Seasonal Naive (Prev Week) | 80.53 | 126.89 | 38.16% | 62.88 | 110.18 | 39.14% | 3.408 | No |
| *28d Hourly Mean (Simple Benchmark)* | — | — | — | *82.85* | *121.59* | *51.57%* | *0.523* | — |

## Interval Coverage & Width (80% Nominal Empirical Band)

Daily coverage evaluates `actual_daily_cnt` strictly against `matched_daily_interval_low/high` (summed over observed hours only), while `predicted_daily_cnt` retains the full 24h forecast for application display.

| Model | Val Hourly Cov | Test Hourly Cov | Mean Hourly Width | Val Daily Cov | Test Daily Cov (Matched) | Complete 24h Days Cov (26d) | Mean Daily Width |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting (ML) | 78.5% | 81.2% | 151.1 | 78.6% | 85.7% | 88.5% | 2,668.8 |
| Random Forest (ML) | 78.5% | 79.1% | 147.5 | 78.6% | 75.0% | 76.9% | 2,418.6 |
| Classical Seasonal AR | 78.7% | 79.1% | 137.0 | 78.6% | 71.4% | 73.1% | 2,107.2 |
| Seasonal Naive | 78.7% | 84.9% | 236.8 | 78.6% | 82.1% | 88.5% | 4,077.0 |

## Segmented Test Performance (Weekday/Weekend & Holiday/Ordinary)

| Model | Weekday MAE (478h) | Weekend MAE (192h) | Ordinary Day MAE (647h) | Public Holiday MAE (23h, Dec 25) |
|---|---:|---:|---:|---:|
| **HistGradientBoosting (ML)** | **43.00** | **49.46** | **45.54** | **25.41** |
| Random Forest (ML) | 44.86 | 50.04 | 45.69 | 64.60 |
| Classical Seasonal AR | 46.82 | 54.08 | 48.73 | 53.57 |
| Seasonal Naive (Prev Week) | 67.06 | 52.47 | 58.10 | 197.35 |

## Impact of Missing-Observation Correction (Before vs. After)

Removing `0.0` grid-imputation contamination from unobserved timestamps (ensuring lags/rolling windows use genuinely observed history and `ClassicalSeasonalAR` treats unobserved slots neutrally as `0.0` anomaly instead of `-seasonal`):
- **HistGradientBoosting:** Val RMSE improved `82.18 -> 80.02`; Test MAE `45.20 -> 44.85`; Christmas Holiday MAE improved `44.26 -> 25.41`.
- **Classical Seasonal AR:** Test MAE improved `50.96 -> 48.90`; Test RMSE improved `89.09 -> 85.53` (`sar_w28_ar24_reg` selected on validation).
