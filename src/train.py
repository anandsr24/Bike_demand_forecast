"""Chronological training, hyperparameter tuning, global importance, and uncertainty calibration."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    ARTIFACT_VERSION,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TEST_DAYS,
    VAL_DAYS,
    get_logger,
)
from src.data_preprocessing import (
    extract_observed_holidays,
    get_chronological_splits,
    load_raw_data,
    preprocess_hourly_data,
)
from src.feature_engineering import FEATURE_COLUMNS, build_feature_matrix_over_dates
from src.forecasting import (
    ClassicalSeasonalARForecaster,
    MLDemandForecaster,
    SeasonalNaiveForecaster,
    generate_24h_forecast,
)

logger = get_logger("bikeshare_ai.train")


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Weighted Absolute Percentage Error, guarding against zero total demand."""
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def _evaluate_on_dates(
    hourly_df: pd.DataFrame,
    dates: tuple[pd.Timestamp, ...],
    model_key: str,
    model_obj: Any,
    holiday_dates: set[str],
) -> tuple[float, float, float, pd.DataFrame]:
    """Run rolling 24h forecast evaluation over `dates` using observed hours only."""
    obs_lookup = hourly_df.loc[hourly_df["is_observed"], ["timestamp", "cnt"]]
    records: list[pd.DataFrame] = []

    for dt in dates:
        origin = pd.Timestamp(dt).normalize()
        hist_slice = hourly_df.loc[hourly_df["timestamp"] < origin]
        res = generate_24h_forecast(
            history_df=hist_slice,
            forecast_origin=origin,
            model_key=model_key,
            model_obj=model_obj,
            holiday_dates=holiday_dates,
        )
        merged = res.forecast_df.merge(obs_lookup, on="timestamp", how="inner")
        records.append(merged)

    eval_df = pd.concat(records, ignore_index=True)
    eval_df["residual"] = eval_df["cnt"] - eval_df["predicted_cnt"]
    y_true = eval_df["cnt"].to_numpy(dtype=float)
    y_pred = eval_df["predicted_cnt"].to_numpy(dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    wape = compute_wape(y_true, y_pred)
    return mae, rmse, wape, eval_df


def _compute_uncertainty_profile(val_eval_df: pd.DataFrame) -> dict[str, Any]:
    """Estimate empirical hourly and daily residual quantiles & widths from validation set."""
    hourly_q10: dict[str, float] = {}
    hourly_q90: dict[str, float] = {}
    hourly_mae: dict[str, float] = {}

    for hr, grp in val_eval_df.groupby("hr"):
        res = grp["residual"].to_numpy(dtype=float)
        hourly_q10[str(int(hr))] = float(np.quantile(res, 0.10))
        hourly_q90[str(int(hr))] = float(np.quantile(res, 0.90))
        hourly_mae[str(int(hr))] = float(np.mean(np.abs(res)))

    low_h = np.clip(
        val_eval_df["predicted_cnt"] + val_eval_df["hr"].map(lambda h: hourly_q10[str(int(h))]),
        0.0,
        None,
    )
    high_h = np.clip(
        val_eval_df["predicted_cnt"] + val_eval_df["hr"].map(lambda h: hourly_q90[str(int(h))]),
        0.0,
        None,
    )
    in_band_h = (val_eval_df["cnt"] >= low_h) & (val_eval_df["cnt"] <= high_h)
    mean_hourly_width = float((high_h - low_h).mean())

    daily = (
        val_eval_df.groupby("dteday")[["cnt", "predicted_cnt"]]
        .sum()
        .assign(residual=lambda d: d["cnt"] - d["predicted_cnt"])
    )
    daily_res = daily["residual"].to_numpy(dtype=float)
    d_q10 = float(np.quantile(daily_res, 0.10))
    d_q90 = float(np.quantile(daily_res, 0.90))
    low_d = np.clip(daily["predicted_cnt"] + d_q10, 0.0, None)
    high_d = np.clip(daily["predicted_cnt"] + d_q90, 0.0, None)
    in_band_d = (daily["cnt"] >= low_d) & (daily["cnt"] <= high_d)
    mean_daily_width = float((high_d - low_d).mean())

    y_true = val_eval_df["cnt"].to_numpy(dtype=float)
    y_pred = val_eval_df["predicted_cnt"].to_numpy(dtype=float)

    return {
        "val_days_count": int(daily.shape[0]),
        "val_mae": float(mean_absolute_error(y_true, y_pred)),
        "val_rmse": float(root_mean_squared_error(y_true, y_pred)),
        "val_wape": compute_wape(y_true, y_pred),
        "val_empirical_80pct_coverage": float(in_band_h.mean()),
        "val_mean_hourly_width": mean_hourly_width,
        "val_daily_80pct_coverage": float(in_band_d.mean()),
        "val_mean_daily_width": mean_daily_width,
        "hourly_q10": hourly_q10,
        "hourly_q90": hourly_q90,
        "hourly_mae": hourly_mae,
        "daily_q10": d_q10,
        "daily_q90": d_q90,
        "daily_mae": float(np.mean(np.abs(daily_res))),
    }


def _compute_validation_feature_importance(
    model_key: str,
    val_model: MLDemandForecaster,
    val_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Compute permutation importance strictly on the chronological validation split."""
    X_val = val_matrix[list(FEATURE_COLUMNS)]
    y_val = val_matrix["cnt"].to_numpy(dtype=float)
    perm = permutation_importance(
        val_model.estimator,
        X_val,
        y_val,
        n_repeats=5,
        random_state=RANDOM_SEED,
        scoring="neg_mean_absolute_error",
    )
    df_imp = pd.DataFrame(
        {
            "model_key": model_key,
            "feature": list(FEATURE_COLUMNS),
            "importance_mae_increase": np.round(perm.importances_mean, 4),
            "importance_std": np.round(perm.importances_std, 4),
        }
    ).sort_values("importance_mae_increase", ascending=False)
    return df_imp.reset_index(drop=True)


def run_training(
    models_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute chronological tuning, global importance, uncertainty calibration, and saving."""
    t_start = time.perf_counter()
    m_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    o_dir = Path(outputs_dir) if outputs_dir is not None else OUTPUTS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holiday_dates = extract_observed_holidays(raw_df)
    splits = get_chronological_splits(hourly_df, test_days=TEST_DAYS, val_days=VAL_DAYS)

    pre_test_hourly = hourly_df.loc[hourly_df["date"] <= splits.val_end_date].copy()
    train_only_hourly = hourly_df.loc[hourly_df["date"] <= splits.train_end_date].copy()
    pre_test_dates = splits.train_dates + splits.val_dates

    # Build origin-anchored pre-test feature matrix ONCE (no duplicate computation)
    logger.info("Building leakage-free pre-test feature matrix (%d days)...", len(pre_test_dates))
    pre_test_matrix = build_feature_matrix_over_dates(
        pre_test_hourly, pre_test_dates, holiday_dates=holiday_dates, observed_only=True
    )
    train_matrix = pre_test_matrix.loc[
        pre_test_matrix["date"] <= splits.train_end_date
    ].reset_index(drop=True)
    val_matrix = pre_test_matrix.loc[
        pre_test_matrix["date"] >= splits.val_start_date
    ].reset_index(drop=True)

    tuning_rows: list[dict[str, Any]] = []
    val_y = val_matrix["cnt"].to_numpy(dtype=float)

    # 1. Tune HistGradientBoosting configurations strictly on validation split
    hgb_candidates = [
        (
            "hgb_lr03_d5",
            {"learning_rate": 0.03, "max_iter": 300, "max_depth": 5, "max_leaf_nodes": 31, "l2_regularization": 0.1},
        ),
        (
            "hgb_lr05_d6",
            {"learning_rate": 0.05, "max_iter": 300, "max_depth": 6, "max_leaf_nodes": 31, "l2_regularization": 0.1},
        ),
        (
            "hgb_lr08_d7",
            {"learning_rate": 0.08, "max_iter": 250, "max_depth": 7, "max_leaf_nodes": 45, "l2_regularization": 1.0},
        ),
        (
            "hgb_lr05_d4_reg",
            {"learning_rate": 0.05, "max_iter": 400, "max_depth": 4, "max_leaf_nodes": 15, "l2_regularization": 1.0},
        ),
    ]
    best_hgb_cfg = None
    best_hgb_rmse = float("inf")

    for cfg_id, params in hgb_candidates:
        t0 = time.perf_counter()
        cand = MLDemandForecaster("HistGradientBoostingRegressor", params=params, random_state=RANDOM_SEED, model_key="ml_hgb")
        cand.fit_matrix(train_matrix)
        preds = cand.predict_matrix(val_matrix)
        val_mae = float(mean_absolute_error(val_y, preds))
        val_rmse = float(root_mean_squared_error(val_y, preds))
        val_wape = compute_wape(val_y, preds)
        elapsed = time.perf_counter() - t0
        tuning_rows.append(
            {
                "model_family": "ml_hgb",
                "config_id": cfg_id,
                "estimator_type": "HistGradientBoostingRegressor",
                "params_json": json.dumps(params, sort_keys=True),
                "val_mae": round(val_mae, 4),
                "val_rmse": round(val_rmse, 4),
                "val_wape": round(val_wape, 4),
                "runtime_sec": round(elapsed, 4),
                "selected": False,
            }
        )
        if val_rmse < best_hgb_rmse:
            best_hgb_rmse = val_rmse
            best_hgb_cfg = (cfg_id, params)

    assert best_hgb_cfg is not None
    for row in tuning_rows:
        if row["model_family"] == "ml_hgb" and row["config_id"] == best_hgb_cfg[0]:
            row["selected"] = True

    # 2. Tune RandomForest configurations strictly on validation split
    rf_candidates = [
        ("rf_n80_d10", {"n_estimators": 80, "max_depth": 10, "min_samples_leaf": 5}),
        ("rf_n100_d12", {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 5}),
        ("rf_n120_d14", {"n_estimators": 120, "max_depth": 14, "min_samples_leaf": 3}),
    ]
    best_rf_cfg = None
    best_rf_rmse = float("inf")

    for cfg_id, params in rf_candidates:
        t0 = time.perf_counter()
        cand = MLDemandForecaster("RandomForestRegressor", params=params, random_state=RANDOM_SEED, model_key="ml_rf")
        cand.fit_matrix(train_matrix)
        preds = cand.predict_matrix(val_matrix)
        val_mae = float(mean_absolute_error(val_y, preds))
        val_rmse = float(root_mean_squared_error(val_y, preds))
        val_wape = compute_wape(val_y, preds)
        elapsed = time.perf_counter() - t0
        tuning_rows.append(
            {
                "model_family": "ml_rf",
                "config_id": cfg_id,
                "estimator_type": "RandomForestRegressor",
                "params_json": json.dumps(params, sort_keys=True),
                "val_mae": round(val_mae, 4),
                "val_rmse": round(val_rmse, 4),
                "val_wape": round(val_wape, 4),
                "runtime_sec": round(elapsed, 4),
                "selected": False,
            }
        )
        if val_rmse < best_rf_rmse:
            best_rf_rmse = val_rmse
            best_rf_cfg = (cfg_id, params)

    assert best_rf_cfg is not None
    for row in tuning_rows:
        if row["model_family"] == "ml_rf" and row["config_id"] == best_rf_cfg[0]:
            row["selected"] = True

    # 3. Tune Classical Seasonal AR strictly on validation split
    classical_candidates = [
        ("sar_w14_ar6", {"seasonal_window_days": 14, "ar_order": 6, "ar_alpha": 10.0}),
        ("sar_w28_ar12", {"seasonal_window_days": 28, "ar_order": 12, "ar_alpha": 10.0}),
        ("sar_w28_ar24_reg", {"seasonal_window_days": 28, "ar_order": 24, "ar_alpha": 50.0}),
        ("sar_w56_ar12", {"seasonal_window_days": 56, "ar_order": 12, "ar_alpha": 25.0}),
    ]
    best_cl_cfg = None
    best_cl_rmse = float("inf")

    for cfg_id, params in classical_candidates:
        t0 = time.perf_counter()
        cand_cl = ClassicalSeasonalARForecaster(**params).fit(train_only_hourly)
        val_mae, val_rmse, val_wape, _ = _evaluate_on_dates(
            pre_test_hourly, splits.val_dates, "classical_sar", cand_cl, holiday_dates
        )
        elapsed = time.perf_counter() - t0
        tuning_rows.append(
            {
                "model_family": "classical_sar",
                "config_id": cfg_id,
                "estimator_type": "ClassicalSeasonalARForecaster",
                "params_json": json.dumps(params, sort_keys=True),
                "val_mae": round(val_mae, 4),
                "val_rmse": round(val_rmse, 4),
                "val_wape": round(val_wape, 4),
                "runtime_sec": round(elapsed, 4),
                "selected": False,
            }
        )
        if val_rmse < best_cl_rmse:
            best_cl_rmse = val_rmse
            best_cl_cfg = (cfg_id, params)

    assert best_cl_cfg is not None
    for row in tuning_rows:
        if row["model_family"] == "classical_sar" and row["config_id"] == best_cl_cfg[0]:
            row["selected"] = True

    pd.DataFrame(tuning_rows).to_csv(o_dir / "tuning_results.csv", index=False)

    # 4. Validation-stage residuals & permutation importance (BEFORE refitting on train+val)
    logger.info("Computing validation residuals & global feature importance...")
    naive_model = SeasonalNaiveForecaster()
    _, _, _, val_naive_df = _evaluate_on_dates(
        pre_test_hourly, splits.val_dates, "seasonal_naive", naive_model, holiday_dates
    )

    val_hgb_model = MLDemandForecaster(
        "HistGradientBoostingRegressor", params=best_hgb_cfg[1], random_state=RANDOM_SEED, model_key="ml_hgb"
    ).fit_matrix(train_matrix)
    _, _, _, val_hgb_df = _evaluate_on_dates(
        pre_test_hourly, splits.val_dates, "ml_hgb", val_hgb_model, holiday_dates
    )

    val_rf_model = MLDemandForecaster(
        "RandomForestRegressor", params=best_rf_cfg[1], random_state=RANDOM_SEED, model_key="ml_rf"
    ).fit_matrix(train_matrix)
    _, _, _, val_rf_df = _evaluate_on_dates(
        pre_test_hourly, splits.val_dates, "ml_rf", val_rf_model, holiday_dates
    )

    val_cl_model = ClassicalSeasonalARForecaster(**best_cl_cfg[1]).fit(train_only_hourly)
    _, _, _, val_cl_df = _evaluate_on_dates(
        pre_test_hourly, splits.val_dates, "classical_sar", val_cl_model, holiday_dates
    )

    # Global validation-set permutation importance for both ML models
    global_imp_df = pd.concat(
        [
            _compute_validation_feature_importance("ml_hgb", val_hgb_model, val_matrix),
            _compute_validation_feature_importance("ml_rf", val_rf_model, val_matrix),
        ],
        ignore_index=True,
    )
    global_imp_df.to_csv(m_dir / "global_feature_importance.csv", index=False)

    # 5. Refit selected models on full pre-test period (train + val <= 2012-12-03)
    logger.info("Refitting selected models on pre-test history (train + val)...")
    final_hgb_model = MLDemandForecaster(
        "HistGradientBoostingRegressor", params=best_hgb_cfg[1], random_state=RANDOM_SEED, model_key="ml_hgb"
    ).fit_matrix(pre_test_matrix)
    final_rf_model = MLDemandForecaster(
        "RandomForestRegressor", params=best_rf_cfg[1], random_state=RANDOM_SEED, model_key="ml_rf"
    ).fit_matrix(pre_test_matrix)
    final_cl_model = ClassicalSeasonalARForecaster(**best_cl_cfg[1]).fit(pre_test_hourly)

    # Pre-test background sample for additive Shapley attribution
    rng = np.random.default_rng(RANDOM_SEED)
    bg_size = min(200, len(pre_test_matrix))
    bg_idx = rng.choice(len(pre_test_matrix), size=bg_size, replace=False)
    pre_test_matrix.iloc[bg_idx][list(FEATURE_COLUMNS)].reset_index(drop=True).to_csv(
        m_dir / "ml_background_sample.csv", index=False
    )

    joblib.dump(naive_model, m_dir / "seasonal_naive.joblib")
    joblib.dump(final_hgb_model, m_dir / "ml_forecaster.joblib")
    joblib.dump(final_rf_model, m_dir / "rf_forecaster.joblib")
    joblib.dump(final_cl_model, m_dir / "classical_forecaster.joblib")

    obs_pre_test = pre_test_hourly.loc[pre_test_hourly["is_observed"]]
    daily_totals = obs_pre_test.groupby("dteday")["cnt"].sum()
    uncertainty_stats = {
        "artifact_version": ARTIFACT_VERSION,
        "method": "Empirical 10th-90th percentile residuals from chronological 28-day validation window",
        "calibration_note": (
            "Intervals reflect historical validation error quantiles (80% nominal); "
            "coverage and width are empirically measured on validation and test splits separately."
        ),
        "models": {
            "seasonal_naive": _compute_uncertainty_profile(val_naive_df),
            "ml_hgb": _compute_uncertainty_profile(val_hgb_df),
            "ml_rf": _compute_uncertainty_profile(val_rf_df),
            "classical_sar": _compute_uncertainty_profile(val_cl_df),
        },
        "training_distribution": {
            "hourly_p01": float(np.quantile(obs_pre_test["cnt"], 0.01)),
            "hourly_p95": float(np.quantile(obs_pre_test["cnt"], 0.95)),
            "hourly_p99": float(np.quantile(obs_pre_test["cnt"], 0.99)),
            "hourly_max": float(obs_pre_test["cnt"].max()),
            "daily_p05": float(np.quantile(daily_totals, 0.05)),
            "daily_p95": float(np.quantile(daily_totals, 0.95)),
            "daily_max": float(daily_totals.max()),
            "holiday_fraction": float(obs_pre_test["holiday"].mean()),
            "recent_24h_mean_p05": float(np.quantile(pre_test_matrix["origin_last_24h_mean"], 0.05)),
            "recent_24h_mean_p95": float(np.quantile(pre_test_matrix["origin_last_24h_mean"], 0.95)),
        },
    }
    (m_dir / "uncertainty_stats.json").write_text(
        json.dumps(uncertainty_stats, indent=2), encoding="utf-8"
    )

    total_time = time.perf_counter() - t_start
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset_rows_raw": int(len(raw_df)),
        "dataset_rows_grid": int(len(hourly_df)),
        "splits": {
            "train_start": splits.min_date.strftime("%Y-%m-%d"),
            "train_end": splits.train_end_date.strftime("%Y-%m-%d"),
            "val_start": splits.val_start_date.strftime("%Y-%m-%d"),
            "val_end": splits.val_end_date.strftime("%Y-%m-%d"),
            "test_start": splits.test_start_date.strftime("%Y-%m-%d"),
            "test_end": splits.test_end_date.strftime("%Y-%m-%d"),
            "train_days": len(splits.train_dates),
            "val_days": len(splits.val_dates),
            "test_days": len(splits.test_dates),
        },
        "weather_handling": (
            "Approach 1: Exclude future target-day weather features (temp, atemp, hum, windspeed, weathersit) "
            "and sub-counts (casual, registered) because future weather is unavailable at forecast origin."
        ),
        "features": list(FEATURE_COLUMNS),
        "selected_models": {
            "ml_hgb": {
                "config_id": best_hgb_cfg[0],
                "estimator_type": "HistGradientBoostingRegressor",
                "params": best_hgb_cfg[1],
            },
            "ml_rf": {
                "config_id": best_rf_cfg[0],
                "estimator_type": "RandomForestRegressor",
                "params": best_rf_cfg[1],
            },
            "classical_sar": {
                "config_id": best_cl_cfg[0],
                "estimator_type": "ClassicalSeasonalARForecaster",
                "params": best_cl_cfg[1],
            },
            "seasonal_naive": {
                "config_id": "prev_week_168h",
                "estimator_type": "SeasonalNaiveForecaster",
                "params": {"seasonal_lag_hours": 168},
            },
        },
        "training_runtime_sec": round(total_time, 3),
    }
    (m_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Training & tuning completed in %.2fs.", total_time)
    return metadata


if __name__ == "__main__":
    run_training()
