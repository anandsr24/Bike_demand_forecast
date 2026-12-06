# BikeShare AI — 3–5 Minute Demo Script

## Setup (Before Presenting)
Launch locally:
```powershell
streamlit run app.py
```
Keep the browser open at `http://localhost:8501`.

---

## 0:00 – 0:45 | Problem & Leakage-Safe Architecture (Sidebar + Header)
1. **Point to the Header & Sidebar:**
   > "BikeShare AI forecasts next-day 24-hour bike rental demand on the UCI Bike Sharing dataset (`2011–2012`). Notice the date picker distinguishes **Future Forecast Mode (`2013-01-01`)**—tomorrow after the dataset ends—from **Historical Backtesting (`2012-12-04` to `2012-12-31`)**, which is our reserved 28-day holdout test window."
2. **Highlight Leakage Safeguards:**
   > "At midnight forecast origin `00:00`, the system strictly truncates history before `00:00`, excludes unavailable target-day weather, and avoids intraday lags like `lag_1h` that would leak same-day morning counts into evening forecasts."

---

## 0:45 – 2:00 | Tab 1: Overview, What-If Simulator & Operator Actions
1. **Review KPIs & 24h Chart (`2013-01-01`):**
   > "Here are the four executive KPIs—predicted daily total, top peak hour, and the 28-day historical MAE (`45.20`) and RMSE (`74.54`)—alongside the 24-hour curve with empirical 80% prediction bands."
2. **Switch Date to `2012-12-25` (Christmas Day Backtest):**
   > "When we switch to Christmas Day, two things happen immediately: first, the **Actual Recorded Rentals** dashed line appears for honest backtesting; second, our **Rare Condition (Public Holiday)** warning fires because holidays make up under 3% of training history."
3. **Open the What-If Scenario Simulator:**
   > "Without touching historical data, an operator can test forecast-time scenarios—like forcing a Weekday schedule or scaling recent ridership momentum by `+20%`—and immediately compare the orange scenario curve against the baseline."
4. **Show Top 3 Peak Hours & Operator Recommendations:**
   > "Below the chart are the top 3 peak hours and measurable system-level recommendations—including staging deadlines and a lowest-demand 4-hour maintenance window—without inventing station-level inventories."

---

## 2:00 – 3:00 | Tab 2: Explainable AI (Model-Specific & Verified)
1. **Inspect Hour Selector & Additive Shapley Chart:**
   > "In Explainable AI, we can inspect any hour `00:00–23:00`. For `HistGradientBoosting` and `Random Forest`, we compute **exact 8-group Shapley values** that reconcile additively (`Baseline + Sum(Contributions) = Prediction` to `< 0.01` error)."
2. **Switch Model in Sidebar to `Seasonal Naive` and `Classical Seasonal AR`:**
   > "Notice that switching models dynamically updates everything: `Seasonal Naive` shows the exact prior-week timestamp it copied, while `Classical Seasonal AR` shows its seasonal baseline plus `AR(12)` momentum."
3. **Point to Global Importance & Fidelity Perturbation Test:**
   > "On the right, validation permutation importance shows `same_hour_daytype_28d_mean` and `lag_336h/168h` dominate, and the live perturbation check verifies the active model moves in the claimed direction."

---

## 3:00 – 4:00 | Tab 3 & Tab 5: Model Lab & Model Reliability
1. **Open Tab 3 (`Model Lab`):**
   > "In Model Lab, all 4 models plus a simple 28-day hourly benchmark are compared on both validation and final 28-day test metrics (`MAE`, `RMSE`, `WAPE`, and `Runtime`), plus all 11 chronological tuning runs. `HistGradientBoosting` was selected strictly from validation RMSE (`82.18`)."
2. **Open Tab 5 (`Model Reliability`):**
   > "In Model Reliability, we inspect empirical 80% interval coverage (`80.6%` hourly, `82.1%` daily for HGB), 28-day daily backtests, residual distributions, hourly error heatmaps, and segment errors—including why `HistGradientBoosting` (`44.26` MAE) dramatically outperforms `Seasonal Naive` (`197.35` MAE) on holidays."

---

## 4:00 – 4:30 | Tab 4 & Wrap-Up
1. **Quickly Show Tab 4 (`Demand Insights`) & Sidebar CSV Download:**
   > "Demand Insights surfaces weekday bimodal commute vs. weekend leisure curves, monthly seasonality, and 2011–2012 trends, and any 24h or 28-day evaluation CSV is one click away. Thank you!"
