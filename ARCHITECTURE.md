# BikeShare AI — System Architecture

## End-to-End Architecture Diagram

```mermaid
flowchart TB
    subgraph Data["1. Data Ingestion & Preprocessing (src/data_preprocessing.py)"]
        RAW["data/hour.csv (17,379 rows, 2011–2012)"]
        GRID["Continuous Hourly Grid (17,544 slots, is_observed flag, NaN for unobserved)"]
        SPLIT["Chronological Split (Train 675d | Val 28d | Test 28d)"]
        RAW --> GRID --> SPLIT
    end

    subgraph Features["2. Forecast-Origin Feature Engine (src/feature_engineering.py)"]
        TRUNC["Strict Truncation: timestamp < forecast_origin (00:00)"]
        CAL["Calendar & Cyclical Features (hr, dow, mnth, weekend, holiday)"]
        LAGS["Observed-Only Lags (24h, 48h, 168h, 336h) & Rolling Stats"]
        EXCL["Excluded Future Columns (temp, atemp, hum, windspeed, weathersit, casual, registered)"]
        SPLIT --> TRUNC
        TRUNC --> CAL
        TRUNC --> LAGS
        EXCL -.blocked.-> TRUNC
    end

    subgraph Training["3. Chronological Training & Tuning (src/train.py)"]
        TUNE["Validation-Only Tuning (11 configs across HGB, RF, Classical SAR)"]
        PERM["Validation Permutation Importance (ml_hgb, ml_rf)"]
        UNC["Validation Residual Quantiles (q10/q90 hourly & daily)"]
        ART["Saved Artifacts (models/*.joblib, uncertainty_stats.json, global_feature_importance.csv)"]
        CAL --> TUNE
        LAGS --> TUNE
        TUNE --> PERM --> ART
        TUNE --> UNC --> ART
    end

    subgraph Forecasting["4. Unified Forecasting & Explainability Package (src/explainability/)"]
        IFACE["generate_24h_forecast() & simulate_what_if_forecast() (src/forecasting.py)"]
        EVAL["Rolling 28-Day Evaluator & Matched Daily Coverage (src/evaluation.py -> outputs/*.csv)"]
        XAI["core.py (8-Group Shapley + OOD Flags) | fidelity.py | stability.py | consistency.py | perturbation.py | reliability.py"]
        REC["System-Wide Operator Recommendations (src/recommendations.py)"]
        ART --> IFACE
        IFACE --> EVAL
        IFACE --> XAI --> REC
    end

    subgraph UI["5. Delivery & CI/CD"]
        APP["Streamlit 2-Tab Dashboard (app.py: Forecast & Daily Plan | Model Performance & Validation)"]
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
| `src/data_preprocessing.py` | CSV validation, continuous 1h grid alignment (`NaN` unobserved, `0.0` preserved), US holiday mapping, chronological splits |
| `src/feature_engineering.py` | Origin-anchored 24h observed-only feature builder shared identically by training, evaluation, and UI |
| `src/forecasting.py` | 4 model classes, `generate_24h_forecast()`, and non-destructive `simulate_what_if_forecast()` |
| `src/train.py` | Validation-only tuning, validation permutation importance, residual calibration, model persistence |
| `src/evaluation.py` | Rolling 28-day out-of-sample evaluation, `evaluate_daily_interval_coverage()` helper, WAPE, hourly/segment breakdowns, 28d benchmark |
| `src/explainability/core.py` | Exact 8-group batched Shapley attribution, daily/peak explanations, live directional fidelity check, empirical uncertainty & OOD flags |
| `src/explainability/fidelity.py` | Total Shapley delta reconciliation ($\Delta \hat{y} \approx \sum \Delta \phi_g$) and directional alignment scoring |
| `src/explainability/stability.py` | Bounded +/-3% continuous input perturbation stability and safe cosine similarity |
| `src/explainability/consistency.py` | Leave-one-out cohort attribution consistency on held-out validation samples (excluding zero-attribution cohorts) |
| `src/explainability/perturbation.py` | Single-feature sensitivity engine on temporary copies preserving calendar invariants |
| `src/explainability/reliability.py` | Validation-only Composite Explanation Trust Score (`0.40 Fid + 0.35 Stab + 0.25 Cons`) & feature reliability table |
| `src/recommendations.py` | Aggregate system-level peak readiness, commute/leisure rhythm, and uncertainty guidance |
| `app.py` | Cached 2-tab Streamlit + Plotly dashboard (`Forecast & Daily Plan` and `Model Performance & Validation`) |
