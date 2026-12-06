"""Core model-specific Explainable AI, fidelity check, and uncertainty warnings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering import FEATURE_COLUMNS, _observed_history_mask, build_forecast_features
from src.forecasting import ForecastResult

# Operator-friendly groupings of forecast-safe ML features (8 groups => 2^8 = 256 coalitions)
ML_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Time of Day (Hour)": ("hr", "hr_sin", "hr_cos"),
    "Day Type (Weekday vs Weekend)": ("dow", "dow_sin", "dow_cos", "is_weekend", "workingday"),
    "Previous Week Demand (7d & 14d ago)": ("lag_168h", "lag_336h"),
    "Recent 1-2 Day Demand (24h & 48h ago)": ("lag_24h", "lag_48h"),
    "Historical Same-Hour Pattern": (
        "same_hour_7d_mean",
        "same_hour_28d_mean",
        "same_hour_daytype_28d_mean",
        "same_hour_daytype_28d_std",
    ),
    "Recent Overall Demand Level": (
        "origin_last_24h_mean",
        "origin_last_24h_std",
        "origin_last_168h_mean",
        "origin_last_3h_mean",
    ),
    "Month / Seasonality": ("mnth", "mnth_sin", "mnth_cos"),
    "Public Holiday Status": ("holiday",),
}


@dataclass
class FidelityCheckResult:
    """Result of the perturbation-based explanation fidelity check."""

    tested_factor: str
    perturbation_description: str
    original_prediction: float
    perturbed_prediction: float
    delta: float
    expected_direction: str
    passed: bool
    summary: str


def _format_hour(hr: int) -> str:
    suffix = "AM" if hr < 12 else "PM"
    h12 = hr % 12
    if h12 == 0:
        h12 = 12
    return f"{h12:02d}:00 {suffix} ({hr:02d}:00)"


def explain_daily_demand(
    forecast_res: ForecastResult,
    history_df: pd.DataFrame,
    actual_day_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate plain-English daily demand summary and comparable-day comparison."""
    f_df = forecast_res.forecast_df
    pred_total = float(f_df["predicted_cnt"].sum())
    origin = forecast_res.forecast_origin
    avail_all = history_df.loc[history_df["timestamp"] < origin]
    avail = avail_all.loc[_observed_history_mask(avail_all)]

    prev_week_date = (origin - pd.Timedelta(days=7)).normalize()
    prev_week_rows = avail.loc[avail["date"] == prev_week_date]
    if prev_week_rows.empty:
        is_wday = int(f_df["workingday"].iloc[0])
        recent_28 = avail.loc[
            (avail["timestamp"] >= origin - pd.Timedelta(days=28))
            & (avail["workingday"] == is_wday)
        ]
        if not recent_28.empty:
            comp_total = float(recent_28.groupby("dteday")["cnt"].sum().mean())
            comp_label = "Recent 28-day same day-type average"
        else:
            comp_total = float(avail.groupby("dteday")["cnt"].sum().mean())
            comp_label = "Historical daily average"
    else:
        comp_total = float(prev_week_rows["cnt"].sum())
        comp_label = f"Same weekday 7 days prior ({prev_week_date.strftime('%Y-%m-%d')})"

    diff = pred_total - comp_total
    has_valid_comp = bool(np.isfinite(comp_total) and comp_total > 0.0)
    pct_change = (diff / comp_total * 100.0) if has_valid_comp else 0.0

    actual_total: float | None = None
    if actual_day_df is not None and not actual_day_df.empty:
        obs = (
            actual_day_df.loc[actual_day_df["is_observed"]]
            if "is_observed" in actual_day_df.columns
            else actual_day_df
        )
        if not obs.empty:
            actual_total = float(obs["cnt"].sum())

    is_holiday = bool(int(f_df["holiday"].iloc[0]) == 1)
    is_weekend = bool(int(f_df["is_weekend"].iloc[0]) == 1)
    day_kind = "public holiday" if is_holiday else ("weekend" if is_weekend else "working weekday")

    direction_word = "higher" if diff >= 0 else "lower"
    if has_valid_comp:
        plain_english = (
            f"For {forecast_res.target_date.strftime('%A, %Y-%m-%d')} ({day_kind}), "
            f"{forecast_res.model_name} forecasts {pred_total:,.0f} total bike rentals "
            f"({abs(diff):,.0f} bikes / {abs(pct_change):.1f}% {direction_word} than {comp_label}: "
            f"{comp_total:,.0f} observed rentals)."
        )
    else:
        plain_english = (
            f"For {forecast_res.target_date.strftime('%A, %Y-%m-%d')} ({day_kind}), "
            f"{forecast_res.model_name} forecasts {pred_total:,.0f} total bike rentals "
            f"(comparable baseline total unavailable or zero)."
        )
    if actual_total is not None:
        err = pred_total - actual_total
        plain_english += (
            f" In historical backtesting, actual recorded demand was {actual_total:,.0f} rentals "
            f"(forecast difference: {err:+,.0f} bikes)."
        )

    return {
        "predicted_total": pred_total,
        "actual_total": actual_total,
        "comparable_label": comp_label,
        "comparable_total": comp_total,
        "difference": diff,
        "pct_change": pct_change,
        "day_kind": day_kind,
        "plain_english": plain_english,
    }


def compute_ml_shapley_batch(
    ml_model: Any,
    feature_rows: pd.DataFrame,
    background_df: pd.DataFrame,
    n_bg: int = 15,
) -> tuple[list[dict[str, float]], list[float], list[float], list[float]]:
    """Vectorized exact 8-group Shapley computation over multiple feature rows.

    Executes one batched model prediction per chunk to achieve 10-20x CPU speedup
    over row-by-row Shapley loops while producing identical mathematical outputs.
    """
    cols = list(FEATURE_COLUMNS)
    group_names = list(ML_FEATURE_GROUPS.keys())
    n_groups = len(group_names)
    n_coalitions = 1 << n_groups

    bg_arr = background_df.iloc[: min(n_bg, len(background_df))][cols].to_numpy(dtype=float)
    X_arr = feature_rows[cols].to_numpy(dtype=float)
    m_bg = len(bg_arr)
    n_rows = len(X_arr)
    if m_bg == 0 or n_rows == 0:
        raise ValueError("Background sample and feature_rows must be non-empty.")

    col_to_idx = {c: i for i, c in enumerate(cols)}
    group_col_indices = [[col_to_idx[c] for c in ML_FEATURE_GROUPS[g]] for g in group_names]

    # Precompute Shapley weight matrix (n_groups, n_coalitions)
    fact = [math.factorial(k) for k in range(n_groups + 1)]
    denom = float(fact[n_groups])
    shapley_weights = np.zeros((n_groups, n_coalitions), dtype=float)
    for i in range(n_groups):
        bit_i = 1 << i
        for mask in range(n_coalitions):
            if mask & bit_i:
                continue
            s_size = mask.bit_count()
            w = (fact[s_size] * fact[n_groups - s_size - 1]) / denom
            shapley_weights[i, mask | bit_i] += w
            shapley_weights[i, mask] -= w

    # Process in moderate chunks to keep peak RAM low (< 50 MB)
    chunk_size = 16
    all_vectors: list[dict[str, float]] = []
    all_baselines: list[float] = []
    all_preds: list[float] = []
    all_recon_errs: list[float] = []

    # Mask lookup table: (n_coalitions, n_features) boolean
    mask_flags = np.zeros((n_coalitions, len(cols)), dtype=bool)
    for mask in range(n_coalitions):
        for g_idx in range(n_groups):
            if (mask >> g_idx) & 1:
                for c_idx in group_col_indices[g_idx]:
                    mask_flags[mask, c_idx] = True

    for start in range(0, n_rows, chunk_size):
        sub_X = X_arr[start : start + chunk_size]
        k_rows = len(sub_X)
        # Shape: (k_rows, n_coalitions, m_bg, n_features)
        batch = np.broadcast_to(
            bg_arr[np.newaxis, np.newaxis, :, :], (k_rows, n_coalitions, m_bg, len(cols))
        ).copy()
        for c_idx in range(len(cols)):
            active_masks = mask_flags[:, c_idx]
            if active_masks.any():
                col_view = batch[:, :, :, c_idx]
                col_view[:, active_masks, :] = sub_X[:, np.newaxis, np.newaxis, c_idx]

        flat_df = pd.DataFrame(batch.reshape(-1, len(cols)), columns=cols)
        preds = ml_model.predict_matrix(flat_df).reshape(k_rows, n_coalitions, m_bg)
        v = preds.mean(axis=2)  # (k_rows, n_coalitions)

        shap_vals = v @ shapley_weights.T  # (k_rows, n_groups)
        for r_i in range(k_rows):
            b_exp = float(v[r_i, 0])
            m_pred = float(v[r_i, n_coalitions - 1])
            s_vec = shap_vals[r_i]
            recon_err = float(abs((b_exp + float(s_vec.sum())) - m_pred))
            all_vectors.append(
                {group_names[g_idx]: round(float(s_vec[g_idx]), 2) for g_idx in range(n_groups)}
            )
            all_baselines.append(b_exp)
            all_preds.append(m_pred)
            all_recon_errs.append(recon_err)

    return all_vectors, all_baselines, all_preds, all_recon_errs


def compute_ml_shapley_contributions(
    ml_model: Any,
    feature_row: pd.DataFrame,
    background_df: pd.DataFrame,
    n_bg: int = 25,
) -> tuple[pd.DataFrame, float, float, float]:
    """Compute exact 8-group Shapley values with additive reconciliation.

    Evaluates all 2^8 = 256 group coalitions against a background sample so that:
        baseline_expected + sum(contributions) == model_prediction
    holds to numerical precision for any tree ensemble (HistGradientBoosting or RandomForest).
    """
    vectors, baselines, preds, recon_errs = compute_ml_shapley_batch(
        ml_model, feature_row.iloc[[0]], background_df, n_bg=n_bg
    )
    vec = vectors[0]
    baseline_expected = baselines[0]
    model_pred = preds[0]
    reconciliation_error = recon_errs[0]

    rows = [
        {
            "factor": g_name,
            "contribution": val,
            "abs_contribution": round(abs(val), 2),
            "direction": "Increases forecast" if val >= 0 else "Decreases forecast",
        }
        for g_name, val in vec.items()
    ]
    contrib_df = (
        pd.DataFrame(rows).sort_values("abs_contribution", ascending=False).reset_index(drop=True)
    )
    return contrib_df, baseline_expected, model_pred, reconciliation_error


def extract_top_peak_hours(
    forecast_res: ForecastResult,
    history_df: pd.DataFrame,
    model_obj: Any | None = None,
    background_df: pd.DataFrame | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Identify top 3 predicted peak hours with model-specific supporting evidence."""
    f_df = forecast_res.forecast_df.copy()
    origin = forecast_res.forecast_origin
    avail_all = history_df.loc[history_df["timestamp"] < origin]
    avail = avail_all.loc[_observed_history_mask(avail_all)]
    w28 = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(days=28)]

    top_rows = f_df.sort_values("predicted_cnt", ascending=False).head(top_k)
    peaks: list[dict[str, Any]] = []

    for rank, row in enumerate(top_rows.itertuples(index=False), start=1):
        hr = int(row.hr)
        wday = int(row.workingday)
        pred = float(row.predicted_cnt)
        hist_slot = w28.loc[(w28["hr"] == hr) & (w28["workingday"] == wday), "cnt"]
        hr_all = avail.loc[avail["hr"] == hr, "cnt"]
        if not hist_slot.empty:
            hist_avg = float(hist_slot.mean())
        elif not hr_all.empty:
            hist_avg = float(hr_all.mean())
        elif not avail.empty:
            hist_avg = float(avail["cnt"].mean())
        else:
            hist_avg = 0.0

        if forecast_res.model_key == "seasonal_naive":
            src_ts = getattr(row, "naive_source_ts", "1 week prior")
            reason = getattr(row, "naive_source_reason", "Previous week same hour")
            evidence = f"Copied directly from observed count at {src_ts} ({reason})."
            factors = [
                f"Previous week anchor: {src_ts}",
                f"28-day same-hour average: {hist_avg:.0f} bikes",
            ]
        elif forecast_res.model_key == "classical_sar":
            s_comp = float(getattr(row, "seasonal_component", pred))
            ar_comp = float(getattr(row, "ar_component", 0.0))
            evidence = (
                f"Trailing seasonal profile contributes {s_comp:.0f} bikes, "
                f"adjusted by {ar_comp:+.0f} bikes from recent autoregressive momentum."
            )
            factors = [
                f"Seasonal baseline: {s_comp:.0f} bikes",
                f"Recent AR momentum: {ar_comp:+.0f} bikes",
                f"28-day same-hour average: {hist_avg:.0f} bikes",
            ]
        else:
            factors = [f"28-day same-hour & day-type average: {hist_avg:.0f} bikes"]
            evidence = f"Recent 28-day average for this hour & day-type is {hist_avg:.0f} bikes."
            if model_obj is not None and background_df is not None:
                row_df = f_df.loc[f_df["hr"] == hr, list(FEATURE_COLUMNS)].iloc[[0]]
                contrib_df, _, _, _ = compute_ml_shapley_contributions(
                    model_obj, row_df, background_df
                )
                top_f = contrib_df.head(3)
                factors = [
                    f"{r.factor}: {r.contribution:+.0f} bikes vs baseline"
                    for r in top_f.itertuples(index=False)
                ]
                top_driver = top_f.iloc[0]
                evidence = (
                    f"Strongest local Shapley driver is '{top_driver['factor']}' "
                    f"({top_driver['contribution']:+.0f} bikes vs expected baseline), "
                    f"with 28d same-hour average {hist_avg:.0f} bikes."
                )

        if 7 <= hr <= 9:
            suggestion = "Pre-position fleet capacity before morning commuter rush."
        elif 16 <= hr <= 19:
            suggestion = "Ensure high bike availability before evening commute peak."
        elif 11 <= hr <= 15:
            suggestion = "Maintain midday availability for leisure and errand trips."
        else:
            suggestion = "Monitor fleet readiness ahead of elevated demand window."

        peaks.append(
            {
                "rank": rank,
                "hr": hr,
                "hour_label": _format_hour(hr),
                "predicted_cnt": round(pred, 1),
                "historical_28d_avg": round(hist_avg, 1),
                "supporting_factors": factors,
                "evidence": evidence,
                "operational_suggestion": suggestion,
            }
        )

    return peaks


def explain_model_prediction(
    forecast_res: ForecastResult,
    history_df: pd.DataFrame,
    model_obj: Any | None = None,
    background_df: pd.DataFrame | None = None,
    target_hour: int | None = None,
) -> dict[str, Any]:
    """Generate model-specific explanation for any selected hour (defaults to peak hour)."""
    f_df = forecast_res.forecast_df
    model_key = forecast_res.model_key
    selected_hr = (
        int(target_hour)
        if target_hour is not None
        else int(f_df.loc[f_df["predicted_cnt"].idxmax(), "hr"])
    )
    hr_row = f_df.loc[f_df["hr"] == selected_hr].iloc[0]

    if model_key == "seasonal_naive":
        unique_reasons = f_df["naive_source_reason"].value_counts().to_dict()
        factors_df = f_df[["hr", "predicted_cnt", "naive_source_ts", "naive_source_reason"]].rename(
            columns={
                "hr": "Hour",
                "predicted_cnt": "Predicted Bikes",
                "naive_source_ts": "Historical Reference Timestamp",
                "naive_source_reason": "Lookup Rule",
            }
        )
        narrative = (
            f"Seasonal Naive directly mirrors observed demand from 7 days prior (with deterministic "
            f"fallbacks when an hour was unrecorded). For {_format_hour(selected_hr)}, it forecasts "
            f"{hr_row['predicted_cnt']:.0f} bikes directly from {hr_row['naive_source_ts']} "
            f"({hr_row['naive_source_reason']}). 24-hour lookup summary: {unique_reasons}."
        )
        return {
            "model_key": model_key,
            "target_hour": selected_hr,
            "method_name": "Previous-Week Historical Observation Lookup",
            "narrative": narrative,
            "factors_df": factors_df,
            "quantified_contributions": False,
            "reconciliation": None,
        }

    if model_key == "classical_sar":
        s_val = float(hr_row["seasonal_component"])
        ar_val = float(hr_row["ar_component"])
        pred_val = float(hr_row["predicted_cnt"])
        factors_df = f_df[["hr", "seasonal_component", "ar_component", "predicted_cnt"]].rename(
            columns={
                "hr": "Hour",
                "seasonal_component": "Seasonal Pattern Component",
                "ar_component": "Recent AR Momentum",
                "predicted_cnt": "Predicted Bikes",
            }
        )
        narrative = (
            f"Classical Seasonal AR decomposes {_format_hour(selected_hr)} into a trailing "
            f"hour-by-daytype seasonal baseline ({s_val:.1f} bikes) plus a recursive AR(12) residual "
            f"momentum adjustment ({ar_val:+.1f} bikes), yielding {pred_val:.1f} predicted bikes."
        )
        return {
            "model_key": model_key,
            "target_hour": selected_hr,
            "method_name": "Seasonal Decomposition + Autoregressive AR(12) Reconciliation",
            "narrative": narrative,
            "factors_df": factors_df,
            "quantified_contributions": True,
            "reconciliation": {
                "baseline_expected": round(s_val, 2),
                "sum_contributions": round(ar_val, 2),
                "predicted_value": round(pred_val, 2),
                "reconciliation_error": round(abs(max(0.0, s_val + ar_val) - pred_val), 4),
            },
        }

    if model_obj is None or background_df is None:
        raise ValueError("ML model and background_df are required for ML explanations.")

    hr_feat_df = f_df.loc[f_df["hr"] == selected_hr, list(FEATURE_COLUMNS)].iloc[[0]]
    contrib_df, baseline_exp, model_pred, recon_err = compute_ml_shapley_contributions(
        model_obj, hr_feat_df, background_df
    )
    top3 = contrib_df.head(3)
    drivers_text = "; ".join(
        f"{r.factor} ({r.contribution:+.1f} bikes)" for r in top3.itertuples(index=False)
    )
    narrative = (
        f"For {forecast_res.model_name} at {_format_hour(selected_hr)} (forecast: {model_pred:.1f} bikes; "
        f"background baseline: {baseline_exp:.1f} bikes), exact 8-group Shapley attribution identifies the "
        f"largest drivers: {drivers_text}. Contributions sum exactly to the difference from baseline "
        f"(reconciliation error: {recon_err:.4f}) and reflect learned associations, not causal effects."
    )
    return {
        "model_key": model_key,
        "target_hour": selected_hr,
        "method_name": "Exact 8-Group Interventional Shapley Attribution",
        "narrative": narrative,
        "factors_df": contrib_df[["factor", "contribution", "direction"]].rename(
            columns={
                "factor": "Feature Group",
                "contribution": "Shapley Contribution (Bikes)",
                "direction": "Effect Direction",
            }
        ),
        "quantified_contributions": True,
        "reconciliation": {
            "baseline_expected": round(baseline_exp, 2),
            "sum_contributions": round(float(contrib_df["contribution"].sum()), 2),
            "predicted_value": round(model_pred, 2),
            "reconciliation_error": round(recon_err, 5),
        },
    }


def validate_explanation_fidelity(
    forecast_res: ForecastResult,
    history_df: pd.DataFrame,
    model_obj: Any | None = None,
    holiday_dates: set[str] | None = None,
) -> FidelityCheckResult:
    """Run a live perturbation experiment to verify model sensitivity matches explanations."""
    f_df = forecast_res.forecast_df
    origin = forecast_res.forecast_origin
    avail = history_df.loc[history_df["timestamp"] < origin].copy()
    peak_hr = int(f_df.loc[f_df["predicted_cnt"].idxmax(), "hr"])
    orig_peak = float(f_df.loc[f_df["hr"] == peak_hr, "predicted_cnt"].iloc[0])

    if forecast_res.model_key == "seasonal_naive":
        target_ts = origin + pd.Timedelta(hours=peak_hr) - pd.Timedelta(hours=168)
        pert_hist = avail.copy()
        mask = pert_hist["timestamp"] == target_ts
        if not mask.any():
            src_str = str(f_df.loc[f_df["hr"] == peak_hr, "naive_source_ts"].iloc[0])
            mask = pert_hist["timestamp"] == pd.Timestamp(src_str)
        pert_hist.loc[mask, "cnt"] = pert_hist.loc[mask, "cnt"] * 1.25 + 10.0
        pert_df = model_obj.predict_24h(pert_hist, origin, holiday_dates=holiday_dates)
        pert_peak = float(pert_df.loc[pert_df["hr"] == peak_hr, "predicted_cnt"].iloc[0])
        delta = pert_peak - orig_peak
        passed = delta > 0
        return FidelityCheckResult(
            tested_factor="Previous Week Same-Hour Observation",
            perturbation_description="Increased prior-week peak-hour count by +25% (+10 bikes) holding other inputs fixed",
            original_prediction=round(orig_peak, 2),
            perturbed_prediction=round(pert_peak, 2),
            delta=round(delta, 2),
            expected_direction="Increase (> 0)",
            passed=passed,
            summary=(
                f"Fidelity check {'PASSED' if passed else 'FAILED'}: raising the cited prior-week count "
                f"shifted the peak-hour forecast from {orig_peak:.1f} to {pert_peak:.1f} ({delta:+.1f} bikes)."
            ),
        )

    if forecast_res.model_key == "classical_sar":
        pert_hist = avail.copy()
        recent_mask = pert_hist["timestamp"] >= (origin - pd.Timedelta(hours=24))
        pert_hist.loc[recent_mask, "cnt"] = pert_hist.loc[recent_mask, "cnt"] * 1.30 + 15.0
        pert_df = model_obj.predict_24h(pert_hist, origin, holiday_dates=holiday_dates)
        orig_total = float(f_df["predicted_cnt"].sum())
        pert_total = float(pert_df["predicted_cnt"].sum())
        delta = pert_total - orig_total
        passed = delta > 0
        return FidelityCheckResult(
            tested_factor="Recent Pre-Origin Demand Momentum & Seasonal Level",
            perturbation_description="Increased prior 24h observed demand by +30% (+15/hr) holding calendar fixed",
            original_prediction=round(orig_total, 2),
            perturbed_prediction=round(pert_total, 2),
            delta=round(delta, 2),
            expected_direction="Increase (> 0)",
            passed=passed,
            summary=(
                f"Fidelity check {'PASSED' if passed else 'FAILED'}: elevating pre-origin demand "
                f"shifted the 24h Classical SAR total from {orig_total:,.1f} to {pert_total:,.1f} "
                f"({delta:+,.1f} bikes)."
            ),
        )

    peak_feat = build_forecast_features(avail, origin, holiday_dates=holiday_dates)
    peak_row = peak_feat.loc[peak_feat["hr"] == peak_hr].copy()
    orig_val = float(model_obj.predict_matrix(peak_row)[0])

    pert_row = peak_row.copy()
    for col in ("lag_168h", "same_hour_7d_mean", "same_hour_daytype_28d_mean", "lag_24h"):
        pert_row[col] = pert_row[col] * 1.25 + 15.0
    pert_val = float(model_obj.predict_matrix(pert_row)[0])
    delta = pert_val - orig_val
    passed = delta > 0
    return FidelityCheckResult(
        tested_factor="Historical Same-Hour & Prior-Week Demand Signals",
        perturbation_description=(
            "Increased lag_24h, lag_168h, same_hour_7d_mean, and same_hour_daytype_28d_mean by +25% (+15 bikes) "
            "while holding calendar, hour, and holiday fixed"
        ),
        original_prediction=round(orig_val, 2),
        perturbed_prediction=round(pert_val, 2),
        delta=round(delta, 2),
        expected_direction="Increase (> 0)",
        passed=passed,
        summary=(
            f"Fidelity check {'PASSED' if passed else 'FAILED'}: increasing the cited historical signals "
            f"moved the peak-hour {forecast_res.model_name} prediction from {orig_val:.1f} to "
            f"{pert_val:.1f} ({delta:+.1f} bikes)."
        ),
    )


def assess_uncertainty_and_conditions(
    forecast_res: ForecastResult,
    history_df: pd.DataFrame,
    uncertainty_stats: dict[str, Any],
) -> dict[str, Any]:
    """Compute validation-residual prediction intervals, widths, and OOD warnings."""
    f_df = forecast_res.forecast_df.copy()
    origin = forecast_res.forecast_origin
    avail_all = history_df.loc[history_df["timestamp"] < origin]
    avail = avail_all.loc[_observed_history_mask(avail_all)]
    model_prof = uncertainty_stats["models"][forecast_res.model_key]
    dist = uncertainty_stats["training_distribution"]

    q10_hourly = f_df["hr"].map(lambda h: float(model_prof["hourly_q10"][str(int(h))]))
    q90_hourly = f_df["hr"].map(lambda h: float(model_prof["hourly_q90"][str(int(h))]))
    f_df["interval_low"] = np.clip(f_df["predicted_cnt"] + q10_hourly, 0.0, None)
    f_df["interval_high"] = np.clip(f_df["predicted_cnt"] + q90_hourly, 0.0, None)
    f_df["interval_width"] = f_df["interval_high"] - f_df["interval_low"]

    pred_total = float(f_df["predicted_cnt"].sum())
    daily_low = max(0.0, pred_total + float(model_prof["daily_q10"]))
    daily_high = max(daily_low, pred_total + float(model_prof["daily_q90"]))
    daily_width = daily_high - daily_low

    warnings: list[dict[str, str]] = []
    if int(f_df["holiday"].iloc[0]) == 1:
        warnings.append(
            {
                "type": "Rare Condition (Public Holiday)",
                "severity": "High",
                "detail": (
                    f"Holidays represent only {dist['holiday_fraction']*100:.1f}% of training hours. "
                    "Commute demand drops sharply and actual error can exceed typical validation bands."
                ),
            }
        )

    recent_24_obs = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(hours=24)]
    recent_24_all = avail_all.loc[avail_all["timestamp"] >= origin - pd.Timedelta(hours=24)]
    recent_24_mean = float(recent_24_obs["cnt"].mean()) if not recent_24_obs.empty else 0.0
    if recent_24_mean < dist["recent_24h_mean_p05"] or recent_24_mean > dist["recent_24h_mean_p95"]:
        warnings.append(
            {
                "type": "Out-of-Distribution Recent Demand Regime",
                "severity": "Medium",
                "detail": (
                    f"Prior 24h average ({recent_24_mean:.1f}/hr) falls outside the central 5th–95th "
                    f"training percentile ({dist['recent_24h_mean_p05']:.1f}–{dist['recent_24h_mean_p95']:.1f}/hr)."
                ),
            }
        )

    if pred_total < dist["daily_p05"] or pred_total > dist["daily_p95"]:
        warnings.append(
            {
                "type": "Extreme Daily Volume Forecast",
                "severity": "Medium",
                "detail": (
                    f"Predicted daily total ({pred_total:,.0f} bikes) falls outside the central 5th–95th "
                    f"training range ({dist['daily_p05']:,.0f}–{dist['daily_p95']:,.0f} bikes)."
                ),
            }
        )

    if "is_observed" in recent_24_all.columns and not recent_24_all["is_observed"].all():
        missing_hrs = int((~recent_24_all["is_observed"]).sum())
        if missing_hrs >= 3:
            warnings.append(
                {
                    "type": "Missing Recent Historical Logs",
                    "severity": "Medium",
                    "detail": (
                        f"{missing_hrs} hours in the preceding 24h were unrecorded in the dataset, "
                        "increasing reliance on longer-range averages."
                    ),
                }
            )

    interval_explanation = (
        f"Hourly and daily intervals use empirical 10th–90th percentile residuals (80% nominal) "
        f"from the 28-day chronological validation set (validation MAE: {model_prof['val_mae']:.1f}, "
        f"validation hourly coverage: {model_prof['val_empirical_80pct_coverage']*100:.1f}%, "
        f"validation daily coverage: {model_prof['val_daily_80pct_coverage']*100:.1f}%). "
        f"Note: Prediction intervals measure historical error spread, not model confidence, and are not "
        f"guaranteed calibrated during holidays or unmodeled weather shocks."
    )

    return {
        "forecast_with_intervals_df": f_df,
        "daily_low": round(daily_low, 0),
        "daily_high": round(daily_high, 0),
        "daily_interval_width": round(daily_width, 0),
        "mean_hourly_width": round(float(f_df["interval_width"].mean()), 1),
        "val_mae": round(float(model_prof["val_mae"]), 2),
        "val_coverage_pct": round(float(model_prof["val_empirical_80pct_coverage"]) * 100.0, 1),
        "val_daily_coverage_pct": round(float(model_prof["val_daily_80pct_coverage"]) * 100.0, 1),
        "interval_explanation": interval_explanation,
        "ood_warnings": warnings,
        "has_warnings": len(warnings) > 0,
    }
