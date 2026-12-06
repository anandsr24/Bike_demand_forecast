# BikeShare AI — System Architecture

## End-to-End Architecture Diagram

```mermaid
flowchart TB
    subgraph Data["1. Data Ingestion & Preprocessing (src/data_preprocessing.py)"]
        RAW["data/hour.csv (17,379 rows, 2011–2012)"]
        GRID["Continuous Hourly Grid (17,544 slots, is_observed flag)"]
        SPLIT["Chronological Split (Train 675d | Val 28d | Test 28d)"]
        RAW --> GRID --> SPLIT
    end

    subgraph Features["2. Forecast-Origin Feature Engine (src/feature_engineering.py)"]
        TRUNC["Strict Truncation: timestamp < forecast_origin (00:00)"]
        CAL["Calendar & Cyclical Features (hr, dow, mnth, weekend, holiday)"]
        LAGS["Safe Historical Lags (24h, 48h, 168h, 336h) & Rolling Stats"]
        EXCL["Excluded Future Columns (temp, hum, windspeed, weathersit, casual, registered)"]
        SPLIT --> TRUNC
        TRUNC --> CAL
        TRUNC --> LAGS
        EXCL -.blocked.-> TRUNC
    end

    subgraph Training["3. Chronological Training & Tuning (src/train.py)"]
        TUNE["Validation Tuning (11 configs across HGB, RF, Classical SAR)"]
        PERM["Validation Permutation Importance (ml_hgb, ml_rf)"]
        UNC["Validation Residual Quantiles (q10/q90 hourly & daily)"]
        ART["Saved Artifacts (models/*.joblib, uncertainty_stats.json, global_feature_importance.csv)"]
        CAL --> TUNE
        LAGS --> TUNE
        TUNE --> PERM --> ART
        TUNE --> UNC --> ART
    end

    subgraph Forecasting["4. Unified Forecasting & XAI Layer"]
        IFACE["generate_24h_forecast() & simulate_what_if_forecast() (src/forecasting.py)"]
        EVAL["Rolling 28-Day Evaluator (src/evaluation.py -> outputs/*.csv)"]
        XAI["Exact 8-Group Shapley + Perturbation Fidelity + OOD Flags (src/explainability.py)"]
        REC["System-Wide Operator Recommendations (src/recommendations.py)"]
        ART --> IFACE
        IFACE --> EVAL
        IFACE --> XAI --> REC
    end

    subgraph UI["5. Delivery & CI/CD"]
        APP["Streamlit 5-Section Dashboard (app.py)"]
        DOCKER["Docker Container (python:3.11-slim, non-root, PORT-aware)"]
        CI["GitHub Actions CI (.github/workflows/ci.yml -> pytest + compileall)"]
        EVAL --> APP
        REC --> APP
        APP --> DOCKER
        APP --> CI
    end
```

## Module Responsibilities

| Module | Single Responsibility |
|---|---|
| `src/config.py` | Relative paths, `ARTIFACT_VERSION`, `RANDOM_SEED=42`, excluded leakage columns, logging setup |
| `src/data_preprocessing.py` | CSV validation, continuous 1h grid alignment, US holiday mapping, chronological splits |
| `src/feature_engineering.py` | Origin-anchored 24h feature builder shared identically by training, evaluation, and UI |
| `src/forecasting.py` | 4 model classes, `generate_24h_forecast()`, and non-destructive `simulate_what_if_forecast()` |
| `src/train.py` | Validation-only tuning, validation permutation importance, residual calibration, model persistence |
| `src/evaluation.py` | Rolling 28-day out-of-sample evaluation, WAPE, hourly/segment breakdowns, simple baseline benchmark |
| `src/explainability.py` | Exact 8-group Shapley attribution, fidelity perturbation checks, empirical uncertainty & OOD flags |
| `src/recommendations.py` | Measurable system-level staffing, peak prep, maintenance window, and uncertainty guidance |
| `app.py` | Cached 5-section Streamlit + Plotly dashboard (`Overview`, `Explainable AI`, `Model Lab`, `Demand Insights`, `Model Reliability`) |
