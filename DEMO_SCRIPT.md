# BikeShare AI — 3–5 Minute Demo Script

## Setup (Before Presenting)
Launch locally:
```powershell
streamlit run app.py
```
Keep the browser open at `http://localhost:8501`.

---

## 0:00 – 0:45 | Problem & Clean Two-Tab Layout (Tab 1: `Forecast & Daily Plan`)
1. **Point to Header & Controls:**
   > "BikeShare AI forecasts hourly aggregate rentals for non-technical bike-share operations staff on the historical UCI dataset (`2011–2012`), clearly labeled as a historical backtesting replay with default date `2012-12-28` and two operator choices: `HistGradientBoosting (ML) — Recommended` and `Seasonal Naive — Previous Week Baseline`."
2. **Highlight Leakage & Missing-Data Safeguards:**
   > "At midnight forecast origin `00:00`, history is truncated strictly prior to `00:00`, future weather and casual/registered sub-counts are excluded, and missing observations like `2012-12-24 04:00` remain `NaN` gaps rather than zero demand."

---

## 0:45 – 2:15 | Operator Workflow: KPIs, Chart, Peaks, Explanation & Actions
1. **Four KPIs & Hourly Chart:**
   > "Operations staff immediately see Expected Daily Rentals, Peak Demand Hour, Peak Hour Rentals, and Selected Model Test MAE (`44.85` for HistGradientBoosting), plus the 24-hour curve with empirical 80% uncertainty range."
2. **Switch Date to `2012-12-25` (Christmas Day) & Toggle Model:**
   > "On `2012-12-25`, a compact notice flags limited historical holiday evidence without automatically declaring the forecast broken. Switching between HistGradientBoosting and Seasonal Naive updates every KPI, peak table reason, and plain-language daily & peak explanation (`Why does the model expect this demand?`)."
3. **Recommended Planning Action & Advanced Expander:**
   > "Below the explanation is concise citywide rebalancing readiness guidance, plus a collapsed `Advanced: What-If Simulator & Explanation Check` expander for testing forecast-time sensitivity and verifying explanation direction."

---

## 2:15 – 4:00 | Technical Reviewer Evidence (Tab 2: `Model Performance & Validation`)
1. **Sections A–F (Model Comparison, Tuning, Leakage & Intervals):**
   > "In `Model Performance & Validation`, reviewers see all four models compared on validation and holdout test metrics (`HistGradientBoosting` selected strictly by lowest Validation RMSE `80.02`, noting Random Forest `2.910s` and Classical Seasonal AR `2.604s` run faster on CPU), all 11 validation-only tuning configurations, rolling leakage safeguards, and matched observed-hour 80% prediction interval coverage (`85.7%` test daily coverage; `88.5%` on complete 24-hour days)."
2. **Section G–I (Explanation Reliability, Diagnostics & Limitations):**
   > "Collapsed expanders house the Explanation Reliability Monitor (`92.09 / 100` for HistGradientBoosting), residual and scatter diagnostics, hourly error heatmap, tabular ML permutation importance, 4-model segmented breakdowns, historical EDA patterns, and explicit limitations."
