# BikeShare AI

BikeShare AI is a leakage-safe 24-hour hourly bike demand forecasting and operations planning application built on Python and Streamlit. It compares four forecasting approaches under a strict midnight forecast origin, pairs predictions with model-specific explanations and empirical uncertainty ranges, and surfaces actionable citywide planning guidance through a two-tab dashboard.

---

## Problem Statement

City bike-share operations staff need clear, trustworthy next-day hourly demand forecasts to prepare bike availability and shift staffing before peak commuting or leisure windows—without needing machine learning expertise to interpret why demand is expected to rise or fall.

---

## Key Features

- **Rolling 24-Hour Forecasting:** Generates midnight-anchored hourly demand forecasts (`00:00–23:00`) using strictly pre-origin historical observations.
- **Four-Model Comparison:** Evaluates `HistGradientBoosting`, `Random Forest`, `Classical Seasonal AR`, and `Seasonal Naive` on identical observed test hours.
- **Top Three Peak-Hour Identification:** Highlights the three busiest predicted hours with plain-English operational reasons.
- **Model-Specific Explanations:** Provides additive grouped Shapley drivers for tree models and prior-week lookup/seasonal decomposition explanations for time-series baselines.
- **Prediction Intervals & Caution Warnings:** Displays validation-calibrated 80% empirical uncertainty bands alongside out-of-distribution and limited-evidence warnings.
- **Interactive What-If Analysis:** Tests temporary holiday, day-type, and recent-demand momentum assumptions in memory without modifying historical data.
- **Operator-Oriented Recommendations:** Translates citywide hourly forecasts into practical peak readiness and staging-window actions.

---

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed module responsibilities and data flow.

```mermaid
flowchart LR
    A["UCI hour.csv (2011–2012)"] --> B["Preprocessing & 1h Grid (src/data_preprocessing.py)"]
    B --> C["Origin-Safe Features (src/feature_engineering.py)"]
    C --> D["4 Forecasting Models (src/forecasting.py)"]
    D --> E["Training & Rolling Eval (src/train.py, src/evaluation.py)"]
    D --> F["Explainability & Intervals (src/explainability/)"]
    D --> G["Planning Guidance (src/recommendations.py)"]
    E --> H["2-Tab Dashboard (app.py): Forecast & Daily Plan | Model Performance & Validation"]
    F --> H
    G --> H
```

---

## Dataset

- **Source:** UCI Bike Sharing hourly dataset (`data/hour.csv`), representing historical Washington, D.C. Capital Bikeshare rentals from **2011-01-01 to 2012-12-31**.
- **Size & Missing Observations:** Contains `17,379` observed hourly records mapped onto a continuous `17,544`-hour grid (`731 × 24`). The `165` missing timestamps (including two test-period gaps at `2012-12-24 04:00` and `2012-12-25 03:00`) are preserved as `NaN` rather than zero demand and are excluded from lag baselines and accuracy scoring, while genuine zero-rental observations remain `0.0`.

---

## Model Comparison

All four models were evaluated across the 28-day chronological test window (`670` observed hours; see [MODEL_COMPARISON.md](MODEL_COMPARISON.md) for full WAPE, runtime, segmented, and interval details):

| Model | Validation RMSE | Test MAE | Test RMSE |
|---|---:|---:|---:|
| **HistGradientBoosting** | **80.02** | **44.85** | **74.50** |
| Random Forest | 83.91 | 46.34 | 74.80 |
| Classical Seasonal AR | 85.18 | 48.90 | 85.53 |
| Seasonal Naive | 126.89 | 62.88 | 110.18 |

**HistGradientBoosting** was selected strictly because it achieved the lowest chronological validation RMSE (`80.02`). Holdout test metrics are reported separately for independent verification.

---

## Explainability & Uncertainty

- **Model-Specific Explanations:** For `HistGradientBoosting` and `Random Forest`, daily and hourly explanations use additive grouped Shapley attributions across forecast-safe demand and calendar groups (verified with directional perturbation checks and a validation-only Explanation Reliability score of `92.09 / 100` for `HistGradientBoosting`; see [FINAL_AUDIT.md](FINAL_AUDIT.md)). `Classical Seasonal AR` reports seasonal baseline plus autoregressive momentum, and `Seasonal Naive` reports the exact prior-week reference timestamp and missing-hour fallbacks.
- **Empirical Uncertainty:** Shaded 80% hourly and daily prediction intervals are estimated from validation-period residuals and paired with caution flags when recent demand or holiday support is unusual.
- **Reliability vs. Accuracy:** Explanation reliability measures whether explanations faithfully and consistently reflect model behavior—it is **not** forecast accuracy or a guarantee that future demand will fall inside the interval.

---

## Technology Stack

- **Language:** Python
- **Dashboard & Visualization:** Streamlit, Plotly
- **Data & Modeling:** pandas, NumPy, scikit-learn, SciPy, joblib
- **Testing & Packaging:** pytest, Docker (optional container config in `Dockerfile` / `docker-compose.yml`)

---

## Installation & Execution

### 1. Clone the repository
```powershell
git clone https://github.com/anandsr24/Bike_demand_forecast.git
cd Bike_demand_forecast
```

### 2. Create and activate a virtual environment (Python 3.11+)
```powershell
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
# source .venv/bin/activate
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Streamlit dashboard
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Pre-trained models (`models/`) and evaluation outputs (`outputs/`) are already included, so the dashboard works immediately without retraining.

### 5. Optional: Reproduce models, evaluation metrics, and tests
Run the training and rolling evaluation pipelines only if you want to regenerate saved artifacts from `data/hour.csv`:
```powershell
python -m src.train
python -m src.evaluation
python -m pytest tests/ -v
```

---

## Deployment

Deployed on **Streamlit Community Cloud** using repository-relative paths, pinned dependencies (`requirements.txt`), and `app.py` as the entrypoint:

- **Live App:** [bikedemandforecast.streamlit.app](https://bikedemandforecast.streamlit.app/)
- **Source Repository:** [github.com/anandsr24/Bike_demand_forecast](https://github.com/anandsr24/Bike_demand_forecast)
- **Demo / Walkthrough:** [View on Google Drive](https://drive.google.com/file/d/1_oUYEtaxCCKmS2ptAAyflU2irkTRdf6n/view?usp=drivesdk)
---

## Limitations

- **Historical Benchmark Only:** Data reflects 2011–2012 Washington, D.C. ridership and does not represent modern demand levels.
- **Citywide Aggregate Scope:** The dataset contains total system rentals only, without station IDs, dock capacities, or geographic coordinates.
- **No Future Weather Inputs:** Next-day weather (temperature, humidity, wind speed, and weather conditions) and casual/registered rental sub-counts are unknown at midnight forecast origin and excluded.
