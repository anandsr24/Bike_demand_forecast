"""BikeShare AI — Clean Two-Tab Operations Planner & Technical Validation UI."""

from __future__ import annotations

import json
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_DISPLAY_NAMES, MODELS_DIR, OUTPUTS_DIR, TEST_DAYS, VAL_DAYS
from src.data_preprocessing import (
    extract_observed_holidays,
    get_chronological_splits,
    load_raw_data,
    preprocess_hourly_data,
)
from src.explainability import (
    INTERACTIVE_PERTURBATION_SPECS,
    assess_uncertainty_and_conditions,
    compute_explanation_reliability_report,
    explain_daily_demand,
    extract_top_peak_hours,
    run_interactive_perturbation,
    validate_explanation_fidelity,
)
from src.explainability.core import compute_ml_shapley_batch
from src.feature_engineering import FEATURE_COLUMNS, build_feature_matrix_over_dates
from src.forecasting import generate_24h_forecast, simulate_what_if_forecast
from src.recommendations import generate_operator_recommendations

st.set_page_config(
    page_title="BikeShare AI",
    page_icon=":material/directions_bike:",
    layout="wide",
)

PALETTE = {
    "primary": "#0F766E",
    "secondary": "#1E293B",
    "accent": "#D97706",
    "danger": "#DC2626",
    "muted": "#64748B",
}

OPERATOR_MODELS: dict[str, str] = {
    "ml_hgb": "HistGradientBoosting (ML) — Recommended",
    "seasonal_naive": "Seasonal Naive — Previous Week Baseline",
}

PERTURBATION_PLAIN_LABELS: dict[str, str] = {
    "lag_168h": "Previous week demand at the same hour",
    "lag_24h": "Yesterday demand at the same hour",
    "same_hour_daytype_28d_mean": "Typical 28-day demand for this hour & day type",
    "origin_last_24h_mean": "Average hourly demand over the past 24 hours",
    "origin_last_3h_mean": "Late-evening demand momentum (last 3 hours)",
    "holiday": "Public holiday status",
    "is_weekend": "Day type (Weekday vs. Weekend)",
    "mnth": "Calendar month",
}

FEATURE_PLAIN_NAMES: dict[str, str] = {
    "same_hour_daytype_28d_mean": "28-day same-hour & day-type average",
    "same_hour_daytype_28d_std": "28-day same-hour & day-type variability",
    "same_hour_7d_mean": "7-day same-hour average",
    "same_hour_28d_mean": "28-day same-hour average",
    "lag_336h": "Demand 14 days ago (same hour)",
    "lag_168h": "Demand 7 days ago (same hour)",
    "lag_48h": "Demand 2 days ago (same hour)",
    "lag_24h": "Demand yesterday (same hour)",
    "origin_last_24h_mean": "Past 24-hour average demand",
    "origin_last_24h_std": "Past 24-hour demand variability",
    "origin_last_168h_mean": "Past 7-day average demand",
    "origin_last_3h_mean": "Late-evening pre-day demand (last 3h)",
    "hr": "Hour of day",
    "hr_sin": "Time-of-day cycle (sine)",
    "hr_cos": "Time-of-day cycle (cosine)",
    "dow": "Day of week",
    "dow_sin": "Day-of-week cycle (sine)",
    "dow_cos": "Day-of-week cycle (cosine)",
    "is_weekend": "Weekend indicator",
    "workingday": "Working weekday indicator",
    "holiday": "Public holiday indicator",
    "mnth": "Calendar month",
    "mnth_sin": "Seasonal month cycle (sine)",
    "mnth_cos": "Seasonal month cycle (cosine)",
}


@st.cache_data
def load_dataset_and_splits() -> tuple[pd.DataFrame, pd.DataFrame, set[str], Any]:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)
    splits = get_chronological_splits(hourly_df, test_days=TEST_DAYS, val_days=VAL_DAYS)
    return raw_df, hourly_df, holidays, splits


@st.cache_resource
def load_trained_models() -> dict[str, Any]:
    model_paths = {
        "ml_hgb": MODELS_DIR / "ml_forecaster.joblib",
        "ml_rf": MODELS_DIR / "rf_forecaster.joblib",
        "classical_sar": MODELS_DIR / "classical_forecaster.joblib",
        "seasonal_naive": MODELS_DIR / "seasonal_naive.joblib",
    }
    missing = [str(p) for p in model_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Trained model artifacts missing: "
            + ", ".join(missing)
            + ". Run `python -m src.train` first."
        )
    return {k: joblib.load(p) for k, p in model_paths.items()}


@st.cache_data
def load_evaluation_artifacts() -> dict[str, Any]:
    return {
        "metrics_df": pd.read_csv(OUTPUTS_DIR / "model_metrics.csv"),
        "tuning_df": pd.read_csv(OUTPUTS_DIR / "tuning_results.csv"),
        "test_preds_df": pd.read_csv(OUTPUTS_DIR / "predictions.csv"),
        "daily_preds_df": pd.read_csv(OUTPUTS_DIR / "daily_predictions.csv"),
        "error_by_hour_df": pd.read_csv(OUTPUTS_DIR / "error_by_hour.csv"),
        "error_by_segment_df": pd.read_csv(OUTPUTS_DIR / "error_by_segment.csv"),
        "baseline_comp_df": pd.read_csv(OUTPUTS_DIR / "baseline_comparison.csv"),
        "global_imp_df": pd.read_csv(MODELS_DIR / "global_feature_importance.csv"),
        "uncertainty_stats": json.loads(
            (MODELS_DIR / "uncertainty_stats.json").read_text(encoding="utf-8")
        ),
        "metadata": json.loads(
            (MODELS_DIR / "training_metadata.json").read_text(encoding="utf-8")
        ),
        "background_df": pd.read_csv(MODELS_DIR / "ml_background_sample.csv"),
        "eval_summary": json.loads(
            (OUTPUTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8")
        ),
    }


@st.cache_data(max_entries=32)
def get_cached_forecast_bundle(date_str: str, model_key: str) -> dict[str, Any]:
    """Compute and cache 24h forecast, intervals, peak hours, daily factors, and guidance."""
    _, hourly_df, holidays, _ = load_dataset_and_splits()
    models = load_trained_models()
    artifacts = load_evaluation_artifacts()

    target_ts = pd.Timestamp(date_str).normalize()
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]

    forecast_res = generate_24h_forecast(
        history_df=avail_history,
        forecast_origin=target_ts,
        model_key=model_key,
        model_obj=models[model_key],
        holiday_dates=holidays,
    )
    actual_day_df = hourly_df.loc[hourly_df["date"] == target_ts].copy()
    uncertainty_info = assess_uncertainty_and_conditions(
        forecast_res, avail_history, artifacts["uncertainty_stats"]
    )
    forecast_res.forecast_df = uncertainty_info["forecast_with_intervals_df"]
    daily_summary = explain_daily_demand(forecast_res, avail_history, actual_day_df)
    peaks = extract_top_peak_hours(
        forecast_res,
        avail_history,
        model_obj=models[model_key],
        background_df=artifacts["background_df"],
        top_k=3,
    )
    recommendations = generate_operator_recommendations(
        forecast_res, daily_summary, peaks, uncertainty_info
    )

    daily_factor_totals: list[tuple[str, float]] = []
    if model_key in ("ml_hgb", "ml_rf"):
        vectors, _, _, _ = compute_ml_shapley_batch(
            models[model_key],
            forecast_res.forecast_df[list(FEATURE_COLUMNS)],
            artifacts["background_df"],
            n_bg=15,
        )
        totals: dict[str, float] = {}
        for vec in vectors:
            for grp, val in vec.items():
                totals[grp] = totals.get(grp, 0.0) + float(val)
        daily_factor_totals = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)

    return {
        "forecast_res": forecast_res,
        "actual_day_df": actual_day_df,
        "uncertainty_info": uncertainty_info,
        "daily_summary": daily_summary,
        "peaks": peaks,
        "recommendations": recommendations,
        "daily_factor_totals": daily_factor_totals,
    }


@st.cache_data(max_entries=32)
def get_cached_fidelity_check(date_str: str, model_key: str) -> Any:
    """Compute and cache live perturbation fidelity check for the active forecast."""
    _, hourly_df, holidays, _ = load_dataset_and_splits()
    models = load_trained_models()
    bundle = get_cached_forecast_bundle(date_str, model_key)

    target_ts = pd.Timestamp(date_str).normalize()
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]
    return validate_explanation_fidelity(
        bundle["forecast_res"],
        avail_history,
        model_obj=models[model_key],
        holiday_dates=holidays,
    )


@st.cache_data(max_entries=8)
def get_cached_reliability_report(model_key: str) -> dict[str, Any]:
    """Compute and cache Explanation Reliability Monitor scores strictly on validation data."""
    _, hourly_df, holidays, splits = load_dataset_and_splits()
    models = load_trained_models()
    artifacts = load_evaluation_artifacts()

    if model_key not in ("ml_hgb", "ml_rf"):
        return compute_explanation_reliability_report(
            model_key=model_key,
            model_obj=models[model_key],
            val_matrix=pd.DataFrame(),
            background_df=artifacts["background_df"],
        )

    pre_test_hourly = hourly_df.loc[hourly_df["date"] <= splits.val_end_date].copy()
    val_matrix = build_feature_matrix_over_dates(
        pre_test_hourly, splits.val_dates, holiday_dates=holidays, observed_only=True
    )
    return compute_explanation_reliability_report(
        model_key=model_key,
        model_obj=models[model_key],
        val_matrix=val_matrix,
        background_df=artifacts["background_df"],
        sample_size=24,
        n_bg=10,
    )


def _format_plain_peak_reason(peak: dict[str, Any], model_key: str) -> str:
    """Format a short, plain-English peak reason without technical jargon or raw names."""
    if model_key == "seasonal_naive":
        factors = peak.get("supporting_factors", [])
        anchor = factors[0].replace("Previous week anchor: ", "") if factors else "7 days earlier"
        return (
            f"Matches previous-week rentals ({anchor}); "
            f"28-day average for this hour is {peak['historical_28d_avg']:.0f}."
        )

    factors = peak.get("supporting_factors", [])
    if factors:
        match = re.match(r"^(.*?):\s*([+-]?\d+)\s+bikes vs baseline$", factors[0])
        if match:
            grp_name, delta_str = match.group(1), match.group(2)
            delta_val = int(delta_str)
            verb = "adds" if delta_val >= 0 else "lowers demand by"
            return (
                f"{grp_name} ({verb} ~{abs(delta_val):,} rentals vs. typical level); "
                f"28-day average is {peak['historical_28d_avg']:.0f}."
            )
    return f"Recent 28-day average for this hour & day type is {peak['historical_28d_avg']:.0f} rentals."


def _format_peak_narrative(peak: dict[str, Any], model_key: str) -> str:
    """Explain why a peak hour is expected to be busy using actual model-derived figures."""
    hr_lbl = peak["hour_label"]
    pred = peak["predicted_cnt"]
    hist_avg = peak["historical_28d_avg"]

    if model_key == "seasonal_naive":
        factors = peak.get("supporting_factors", [])
        anchor = factors[0].replace("Previous week anchor: ", "") if factors else "7 days prior"
        return (
            f"**{hr_lbl} (~{pred:.0f} expected rentals):** Carried directly from observed demand at `{anchor}` "
            f"(28-day same-hour average: {hist_avg:.0f} rentals)."
        )

    factors = peak.get("supporting_factors", [])
    quantified_parts: list[str] = []
    for item in factors[:2]:
        match = re.match(r"^(.*?):\s*([+-]?\d+)\s+bikes vs baseline$", item)
        if match:
            quantified_parts.append(f"{match.group(1)} ({int(match.group(2)):+,} vs. typical baseline)")
    driver_summary = "; ".join(quantified_parts) if quantified_parts else "historical hourly pattern"
    return (
        f"**{hr_lbl} (~{pred:.0f} expected rentals):** Driven by {driver_summary}, "
        f"consistent with a 28-day same-hour average of {hist_avg:.0f} rentals."
    )


def _find_prep_window(forecast_df: pd.DataFrame) -> tuple[int, int]:
    """Identify the lowest-demand consecutive 4-hour period for rebalancing preparation."""
    ordered = forecast_df.sort_values("hr").reset_index(drop=True)
    preds = ordered["predicted_cnt"].to_numpy(dtype=float)
    best_start = 0
    best_sum = float("inf")
    for start in range(0, max(1, len(preds) - 3)):
        block_sum = float(np.sum(preds[start : start + 4]))
        if block_sum < best_sum:
            best_sum = block_sum
            best_start = start
    return best_start, (best_start + 3) % 24


def _build_hourly_demand_chart(
    forecast_df: pd.DataFrame,
    actual_df: pd.DataFrame | None,
    model_name: str,
    scenario_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build clean hourly demand chart preserving missing actual observations as gaps."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=forecast_df["hr"],
            y=forecast_df["interval_high"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["hr"],
            y=forecast_df["interval_low"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(15, 118, 110, 0.14)",
            name="80% Uncertainty Range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["hr"],
            y=forecast_df["predicted_cnt"],
            mode="lines+markers",
            name=f"Predicted Rentals ({model_name})",
            line=dict(color=PALETTE["primary"], width=3),
            marker=dict(size=6),
        )
    )

    if scenario_df is not None:
        fig.add_trace(
            go.Scatter(
                x=scenario_df["hr"],
                y=scenario_df["predicted_cnt"],
                mode="lines+markers",
                name="What-If Scenario",
                line=dict(color=PALETTE["accent"], width=2.5, dash="dot"),
                marker=dict(size=5),
            )
        )

    if actual_df is not None and not actual_df.empty:
        ordered_actual = actual_df.sort_values("hr").copy()
        actual_y = (
            ordered_actual["cnt"].where(ordered_actual["is_observed"], np.nan)
            if "is_observed" in ordered_actual.columns
            else ordered_actual["cnt"]
        )
        fig.add_trace(
            go.Scatter(
                x=ordered_actual["hr"],
                y=actual_y,
                mode="lines+markers",
                connectgaps=False,
                name="Actual Recorded Rentals",
                line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                marker=dict(size=5, symbol="diamond"),
            )
        )

    fig.update_layout(
        xaxis_title="Hour of day",
        yaxis_title="Number of rentals",
        xaxis=dict(tickmode="linear", tick0=0, dtick=2, range=[-0.3, 23.3]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=35, b=10),
        height=400,
    )
    return fig


def _render_reliability_warnings(uncertainty_info: dict[str, Any]) -> None:
    """Render compact caution warnings only when backend OOD checks trigger."""
    if not uncertainty_info["has_warnings"]:
        return

    for warn in uncertainty_info["ood_warnings"]:
        w_type = warn["type"]
        if w_type == "Rare Condition (Public Holiday)":
            st.info(
                "**Caution — Holiday with Limited Historical Examples:** Public holidays represent a small fraction of "
                "historical observations, so travel patterns can differ from typical weekdays.",
                icon=":material/info:",
            )
        elif w_type == "Out-of-Distribution Recent Demand Regime":
            st.warning(
                f"**Caution — Unusual Recent Demand:** {warn['detail']}",
                icon=":material/warning:",
            )
        elif w_type == "Extreme Daily Volume Forecast":
            st.warning(
                f"**Caution — Unusual Daily Demand Level:** {warn['detail']}",
                icon=":material/warning:",
            )
        elif w_type == "Missing Recent Historical Logs":
            st.warning(
                f"**Caution — Incomplete Recent History:** {warn['detail']}",
                icon=":material/warning:",
            )
        else:
            st.warning(f"**Caution — {w_type}:** {warn['detail']}", icon=":material/warning:")


def _reset_what_if_keys(hol_key: str, dt_key: str, scale_key: str) -> None:
    """Reset What-If widget session keys before widget re-instantiation."""
    st.session_state[hol_key] = "Calendar default"
    st.session_state[dt_key] = "Calendar default"
    st.session_state[scale_key] = 0


def _compute_what_if_scenario(
    avail_history: pd.DataFrame,
    target_ts: pd.Timestamp,
    selected_model_key: str,
    model_obj: Any,
    holidays: set[str],
    hol_opt: str,
    dt_opt: str,
    scale_pct: int | float,
) -> Any | None:
    """Compute an in-memory What-If scenario if any override deviates from default."""
    hol_override = (
        True
        if hol_opt == "Force Public Holiday"
        else (False if hol_opt == "Force Non-Holiday" else None)
    )
    effective_dt = "Calendar default" if selected_model_key == "seasonal_naive" else dt_opt
    scenario_active = (
        hol_override is not None or effective_dt != "Calendar default" or float(scale_pct) != 0.0
    )
    if not scenario_active:
        return None
    return simulate_what_if_forecast(
        history_df=avail_history,
        forecast_origin=target_ts,
        model_key=selected_model_key,
        model_obj=model_obj,
        holiday_dates=holidays,
        holiday_override=hol_override,
        day_type_override=effective_dt,
        recent_demand_scale_pct=float(scale_pct),
    )


def _render_forecast_tab(
    hourly_df: pd.DataFrame,
    holidays: set[str],
    splits: Any,
    models: dict[str, Any],
    metrics_df: pd.DataFrame,
    background_df: pd.DataFrame,
) -> None:
    """Tab 1: Forecast & Daily Plan (Operator View)."""
    min_test_date = splits.test_start_date.date()
    max_test_date = splits.test_end_date.date()
    preferred_default = pd.Timestamp("2012-12-28").date()
    default_date = (
        preferred_default
        if min_test_date <= preferred_default <= max_test_date
        else max_test_date
    )

    # A. Header
    st.title("BikeShare AI")
    st.markdown("**Hourly bike demand forecasting and rebalancing planner**")
    st.caption("Historical demonstration | UCI Bike Sharing Dataset (2011–2012)")

    # B. Forecast Controls
    ctrl_col1, ctrl_col2 = st.columns([1, 2])
    with ctrl_col1:
        selected_date = st.date_input(
            "Historical Test Date",
            value=default_date,
            min_value=min_test_date,
            max_value=max_test_date,
            help=f"Select a historical test date ({min_test_date} to {max_test_date}).",
        )
    with ctrl_col2:
        selected_model_key = st.selectbox(
            "Forecasting Model",
            options=list(OPERATOR_MODELS.keys()),
            index=0,
            format_func=lambda k: OPERATOR_MODELS[k],
            help="HistGradientBoosting is recommended based on chronological validation accuracy.",
        )

    target_ts = pd.Timestamp(selected_date).normalize()
    date_str = target_ts.strftime("%Y-%m-%d")
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]

    bundle = get_cached_forecast_bundle(date_str, selected_model_key)
    forecast_res = bundle["forecast_res"]
    actual_day_df = bundle["actual_day_df"]
    uncertainty_info = bundle["uncertainty_info"]
    daily_summary = bundle["daily_summary"]
    peaks = bundle["peaks"]
    recommendations = bundle["recommendations"]
    daily_factor_totals = bundle["daily_factor_totals"]

    mae_match = metrics_df.loc[metrics_df["model_key"] == selected_model_key, "mae"]
    test_mae_str = f"{float(mae_match.iloc[0]):.2f}" if not mae_match.empty else "N/A"

    # Evaluate What-If controls BEFORE rendering KPIs, chart, and explanation so all stay synchronized
    hol_key = f"wf_hol_{date_str}_{selected_model_key}"
    dt_key = f"wf_dt_{date_str}_{selected_model_key}"
    scale_key = f"wf_scale_{date_str}_{selected_model_key}"
    if selected_model_key == "seasonal_naive" and st.session_state.get(dt_key) != "Calendar default":
        st.session_state[dt_key] = "Calendar default"

    cur_hol_opt = str(st.session_state.get(hol_key, "Calendar default"))
    cur_dt_opt = (
        "Calendar default"
        if selected_model_key == "seasonal_naive"
        else str(st.session_state.get(dt_key, "Calendar default"))
    )
    cur_scale_pct = int(st.session_state.get(scale_key, 0))
    scenario_res = _compute_what_if_scenario(
        avail_history=avail_history,
        target_ts=target_ts,
        selected_model_key=selected_model_key,
        model_obj=models[selected_model_key],
        holidays=holidays,
        hol_opt=cur_hol_opt,
        dt_opt=cur_dt_opt,
        scale_pct=cur_scale_pct,
    )

    # C. Four Main KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Expected Daily Rentals",
            f"{daily_summary['predicted_total']:,.0f}",
            border=True,
        )
    with k2:
        st.metric(
            "Peak Demand Hour",
            peaks[0]["hour_label"],
            border=True,
        )
    with k3:
        st.metric(
            "Peak Hour Rentals",
            f"{peaks[0]['predicted_cnt']:,.0f}",
            border=True,
        )
    with k4:
        st.metric(
            "Test MAE",
            test_mae_str,
            border=True,
        )

    # G. Forecast Reliability Warning (compact; displayed only when triggered)
    _render_reliability_warnings(uncertainty_info)

    if scenario_res is not None:
        scen_diff_banner = scenario_res.total_predicted - daily_summary["predicted_total"]
        st.info(
            f"**Active What-If Scenario:** Adjusted daily forecast is **{scenario_res.total_predicted:,.0f}** "
            f"rentals (**{scen_diff_banner:+,.0f}** vs. baseline **{daily_summary['predicted_total']:,.0f}**). "
            "Reset What-If controls below to clear the overlay.",
            icon=":material/science:",
        )

    # D. Hourly Demand Forecast Chart
    with st.container(border=True):
        c_left, c_right = st.columns([4, 1])
        with c_left:
            st.subheader(f"Expected Hourly Demand — {target_ts.strftime('%A, %Y-%m-%d')}")
        with c_right:
            export_df = forecast_res.forecast_df[
                [
                    "timestamp",
                    "dteday",
                    "hr",
                    "is_weekend",
                    "holiday",
                    "workingday",
                    "predicted_cnt",
                    "interval_low",
                    "interval_high",
                ]
            ].copy()
            export_df["model_key"] = selected_model_key
            export_df["model_name"] = forecast_res.model_name
            if actual_day_df is not None and not actual_day_df.empty:
                export_df = export_df.merge(
                    actual_day_df[["timestamp", "cnt_observed"]], on="timestamp", how="left"
                ).rename(columns={"cnt_observed": "actual_cnt"})
            st.download_button(
                label="Download 24h CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"bikeshare_forecast_{target_ts.strftime('%Y%m%d')}_{selected_model_key}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        fig_24h = _build_hourly_demand_chart(
            forecast_res.forecast_df,
            actual_day_df,
            forecast_res.model_name,
            scenario_df=scenario_res.forecast_df if scenario_res is not None else None,
        )
        st.plotly_chart(fig_24h, width="stretch")
        st.caption(
            "The shaded area represents an uncertainty range estimated from historical validation errors. "
            "It is not a guarantee."
        )

    # E. Top Three Peak Hours
    st.subheader("Top Three Peak Hours")
    peak_rows = [
        {
            "Hour": p["hour_label"],
            "Expected Rentals": int(round(float(p["predicted_cnt"]))),
            "Main Reason": _format_plain_peak_reason(p, selected_model_key),
        }
        for p in peaks
    ]
    st.dataframe(pd.DataFrame(peak_rows), hide_index=True, width="stretch")

    # F. Plain-Language Explanation
    st.subheader("Why does the model expect this demand?")
    with st.container(border=True):
        st.markdown("**1. Daily demand explanation**")
        direction = "higher" if daily_summary["difference"] >= 0 else "lower"
        if daily_summary["comparable_total"] > 0:
            st.write(
                f"Expected total demand ({daily_summary['predicted_total']:,.0f} rentals) is **{direction}** than "
                f"{daily_summary['comparable_label'].lower()} ({daily_summary['comparable_total']:,.0f} rentals) — "
                f"a difference of approximately **{abs(daily_summary['difference']):,.0f} rentals** "
                f"({daily_summary['pct_change']:+.1f}%)."
            )
        else:
            st.write(
                f"Expected total demand is **{daily_summary['predicted_total']:,.0f} rentals** "
                "(comparable baseline total unavailable or zero)."
            )
        if scenario_res is not None:
            scen_diff_txt = scenario_res.total_predicted - daily_summary["predicted_total"]
            st.caption(
                f"Note: The active What-If overlay alters the daily total from {daily_summary['predicted_total']:,.0f} "
                f"to **{scenario_res.total_predicted:,.0f}** rentals ({scen_diff_txt:+,.0f}); "
                "the breakdown below explains the original baseline forecast."
            )

        if selected_model_key == "seasonal_naive":
            f_df = forecast_res.forecast_df
            n_exact = int((f_df["naive_source_reason"] == "Exact prior week same hour").sum())
            n_fallback = 24 - n_exact
            fallback_note = (
                f" For **{n_fallback} missing hour(s)** seven days ago, the baseline used prior observed history fallbacks."
                if n_fallback > 0
                else ""
            )
            st.write(
                f"Seasonal Naive bases all 24 hours directly on observed counts from seven days earlier "
                f"(**{n_exact} of 24 hours** matched directly from last week).{fallback_note}"
            )
        else:
            top_daily = daily_factor_totals[:3]
            if top_daily:
                drivers_text = ", ".join(
                    f"**{grp}** ({val:+,.0f} rentals across 24 hours)"
                    for grp, val in top_daily
                )
                st.write(
                    f"Across the day, the largest historical pattern contributions relative to an average baseline day "
                    f"come from: {drivers_text}."
                )

        st.markdown("**2. Peak-hour explanation**")
        for p in peaks:
            st.markdown(f"- {_format_peak_narrative(p, selected_model_key)}")

    # H. Recommended Planning Action
    st.subheader("Recommended Planning Action")
    top_peak = peaks[0]
    prep_hr = max(0, int(top_peak["hr"]) - 1)
    low_start, low_end = _find_prep_window(forecast_res.forecast_df)
    rhythm_guidance = ""
    if len(recommendations) >= 2 and "Maintenance" not in recommendations[1]["category"]:
        rhythm_guidance = f"\n- {recommendations[1]['recommendation']}"

    action_lines = (
        f"- Prepare bike availability and staff readiness before **{prep_hr:02d}:00** ahead of the busiest "
        f"hour (**{top_peak['hour_label']}**, ~{top_peak['predicted_cnt']:.0f} expected rentals).{rhythm_guidance}\n"
        f"- Use the lower-demand window (**{low_start:02d}:00–{low_end:02d}:59**) to stage bikes ahead of upcoming busy periods."
    )
    with st.container(border=True):
        st.markdown(action_lines)

    # I. Collapsed Expander: Optional Advanced Tools
    with st.expander("Advanced: What-If Simulator & Explanation Check", expanded=False):
        st.markdown("**Forecast-Time What-If Adjustments**")
        st.caption(
            "Test temporary holiday, day-type, or recent-momentum adjustments without changing historical data. "
            "Future weather is never assumed known."
        )
        w1, w2, w3 = st.columns(3)
        with w1:
            st.selectbox(
                "Holiday status",
                options=["Calendar default", "Force Public Holiday", "Force Non-Holiday"],
                key=hol_key,
            )
        with w2:
            st.selectbox(
                "Day-type override",
                options=["Calendar default", "Force Weekday", "Force Weekend"],
                disabled=(selected_model_key == "seasonal_naive"),
                key=dt_key,
                help=(
                    "Unavailable for Seasonal Naive because it copies exact prior-week same-hour observations."
                    if selected_model_key == "seasonal_naive"
                    else "Override weekday vs. weekend calendar encoding for the target day."
                ),
            )
        with w3:
            st.slider(
                "Recent demand adjustment (%)",
                min_value=-30,
                max_value=30,
                value=0,
                step=5,
                key=scale_key,
            )

        if selected_model_key == "seasonal_naive":
            st.caption(
                "Day-type override is disabled for Seasonal Naive because it directly repeats observed counts from 7 days earlier."
            )

        if scenario_res is not None:
            scen_diff = scenario_res.total_predicted - daily_summary["predicted_total"]
            s1, s2, s3 = st.columns(3)
            with s1:
                st.metric("Original Daily Forecast", f"{daily_summary['predicted_total']:,.0f}", border=True)
            with s2:
                st.metric("Adjusted Daily Forecast", f"{scenario_res.total_predicted:,.0f}", border=True)
            with s3:
                st.metric("Difference", f"{scen_diff:+,.0f} rentals", border=True)
            st.button(
                "Reset What-If Scenario",
                key=f"wf_reset_{date_str}_{selected_model_key}",
                on_click=_reset_what_if_keys,
                args=(hol_key, dt_key, scale_key),
            )

        st.divider()
        st.markdown("**Explanation Fidelity Check**")
        fidelity_result = get_cached_fidelity_check(date_str, selected_model_key)
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.metric("Original Prediction", f"{fidelity_result.original_prediction:.1f}", border=True)
        with f2:
            st.metric("Adjusted Prediction", f"{fidelity_result.perturbed_prediction:.1f}", border=True)
        with f3:
            st.metric("Difference", f"{fidelity_result.delta:+.1f}", border=True)
        with f4:
            st.metric("Follows Explanation Direction", "Yes" if fidelity_result.passed else "No", border=True)
        st.caption(
            f"Tested by increasing **{fidelity_result.tested_factor.lower()}** on a temporary copy "
            "(diagnostic check only — not proof of causality)."
        )

        if selected_model_key == "ml_hgb":
            st.divider()
            st.markdown("**Single-feature sensitivity check — changes one model input while keeping other inputs fixed.**")
            st.caption(
                "Diagnostic check on a temporary copy of the selected hour — not a realistic real-world scenario or proof of causation."
            )
            default_hr = int(peaks[0]["hr"])
            p_c1, p_c2 = st.columns([1, 2])
            with p_c1:
                lab_hr = st.selectbox(
                    "Hour to check",
                    options=list(range(24)),
                    index=default_hr,
                    format_func=lambda h: f"{h:02d}:00" + (" (Peak)" if h == default_hr else ""),
                    key=f"pert_hr_{date_str}",
                )
                chosen_feat = st.selectbox(
                    "Factor to adjust",
                    options=list(INTERACTIVE_PERTURBATION_SPECS.keys()),
                    format_func=lambda k: PERTURBATION_PLAIN_LABELS.get(k, k),
                    key=f"pert_feat_{date_str}",
                )

            hour_row_df = forecast_res.forecast_df.loc[
                forecast_res.forecast_df["hr"] == lab_hr, list(FEATURE_COLUMNS)
            ].iloc[[0]].copy()
            spec = INTERACTIVE_PERTURBATION_SPECS[chosen_feat]
            plain_label = PERTURBATION_PLAIN_LABELS.get(chosen_feat, spec["label"])

            with p_c2:
                if spec["kind"] == "numeric":
                    curr_v = float(np.clip(float(hour_row_df[chosen_feat].iloc[0]), spec["min_val"], spec["max_val"]))
                    new_val = st.slider(
                        f"Adjust {plain_label} (current: {curr_v:.0f})",
                        min_value=float(spec["min_val"]),
                        max_value=float(spec["max_val"]),
                        value=curr_v,
                        step=float(spec["step"]),
                        key=f"pert_slider_{chosen_feat}_{lab_hr}_{date_str}",
                    )
                else:
                    opts = spec["options"]
                    curr_c = int(hour_row_df[chosen_feat].iloc[0])
                    opt_keys = list(opts.keys())
                    new_val = st.selectbox(
                        f"Select {plain_label}",
                        options=opt_keys,
                        index=opt_keys.index(curr_c) if curr_c in opt_keys else 0,
                        format_func=lambda k: opts[k],
                        key=f"pert_cat_{chosen_feat}_{lab_hr}_{date_str}",
                    )

            pert_res = run_interactive_perturbation(
                ml_model=models[selected_model_key],
                feature_row=hour_row_df,
                background_df=background_df,
                feature_name=chosen_feat,
                new_value=new_val,
                n_bg=15,
            )
            pm1, pm2, pm3, pm4 = st.columns(4)
            with pm1:
                st.metric("Original Prediction", f"{pert_res.original_prediction:.1f}", border=True)
            with pm2:
                st.metric("Adjusted Prediction", f"{pert_res.perturbed_prediction:.1f}", border=True)
            with pm3:
                st.metric("Difference", f"{pert_res.prediction_delta:+.1f}", border=True)
            with pm4:
                same_dir = (
                    abs(pert_res.prediction_delta) < 1.0
                    or (pert_res.prediction_delta > 0 and pert_res.contribution_delta > 0)
                    or (pert_res.prediction_delta < 0 and pert_res.contribution_delta < 0)
                )
                st.metric(
                    "Matches Direction",
                    "Minimal (<1)" if abs(pert_res.prediction_delta) < 1.0 else ("Yes" if same_dir else "Interaction"),
                    border=True,
                )
            st.caption(pert_res.assessment)
        else:
            st.info(
                "ML attribution perturbation checks are separate from baseline checks and apply only when HistGradientBoosting (ML) is selected.",
                icon=":material/info:",
            )


def _describe_tuning_change(row: pd.Series) -> str:
    """Summarize what setting changed in each hyperparameter configuration."""
    params = json.loads(str(row["params_json"]))
    family = str(row["model_family"])
    if family == "ml_hgb":
        return (
            f"learning_rate={params['learning_rate']}, max_depth={params['max_depth']}, "
            f"max_iter={params['max_iter']}, max_leaf_nodes={params['max_leaf_nodes']}, "
            f"l2_reg={params['l2_regularization']}"
        )
    if family == "ml_rf":
        return (
            f"n_estimators={params['n_estimators']}, max_depth={params['max_depth']}, "
            f"min_samples_leaf={params['min_samples_leaf']}"
        )
    return (
        f"window={params['seasonal_window_days']}d, ar_order={params['ar_order']}, "
        f"ar_alpha={params['ar_alpha']}"
    )


def _render_validation_tab(
    hourly_df: pd.DataFrame,
    splits: Any,
    artifacts: dict[str, Any],
) -> None:
    """Tab 2: Model Performance & Validation (Technical Evidence)."""
    metrics_df: pd.DataFrame = artifacts["metrics_df"]
    tuning_df: pd.DataFrame = artifacts["tuning_df"]
    test_preds_df: pd.DataFrame = artifacts["test_preds_df"]
    daily_preds_df: pd.DataFrame = artifacts["daily_preds_df"]
    error_by_hour_df: pd.DataFrame = artifacts["error_by_hour_df"]
    error_by_segment_df: pd.DataFrame = artifacts["error_by_segment_df"]
    baseline_comp_df: pd.DataFrame = artifacts["baseline_comp_df"]
    global_imp_df: pd.DataFrame = artifacts["global_imp_df"]
    metadata: dict[str, Any] = artifacts["metadata"]
    eval_summary: dict[str, Any] = artifacts["eval_summary"]
    splits_meta = metadata["splits"]

    st.header("Model Performance & Validation")

    # A. Model Comparison
    st.subheader("A. Model Comparison")
    comp_table = metrics_df[
        [
            "model",
            "val_mae",
            "val_rmse",
            "mae",
            "rmse",
            "wape",
            "runtime_sec",
            "is_best_model",
        ]
    ].copy()
    comp_table["is_best_model"] = comp_table["is_best_model"].map({True: "Selected", False: ""})
    comp_table = comp_table.rename(
        columns={
            "model": "Model Name",
            "val_mae": "Validation MAE",
            "val_rmse": "Validation RMSE",
            "mae": "Test MAE",
            "rmse": "Test RMSE",
            "wape": "Test WAPE",
            "runtime_sec": "Evaluation Runtime (s)",
            "is_best_model": "Selected Model",
        }
    )
    st.dataframe(
        comp_table,
        hide_index=True,
        width="stretch",
        column_config={"Test WAPE": st.column_config.NumberColumn(format="percent")},
    )
    st.caption(
        "The final model was selected exclusively using chronological validation performance (lowest Validation RMSE); "
        "holdout test metrics are reported separately for independent evaluation."
    )

    # B. Model Selection Justification
    best_row = metrics_df.loc[metrics_df["is_best_model"]].iloc[0]
    rf_row = metrics_df.loc[metrics_df["model_key"] == "ml_rf"].iloc[0]
    sar_row = metrics_df.loc[metrics_df["model_key"] == "classical_sar"].iloc[0]
    st.subheader("B. Model Selection Justification")
    st.info(
        f"**{best_row['model']}** was selected because it achieved the lowest chronological validation RMSE "
        f"(**{best_row['val_rmse']:.2f}**, validation MAE **{best_row['val_mae']:.2f}**) across all four candidate "
        f"families. Its 28-day rolling CPU evaluation runtime (**{best_row['runtime_sec']:.3f}s**) is well within "
        f"CPU deployment requirements — though Random Forest (**{rf_row['runtime_sec']:.3f}s**) and Classical Seasonal AR "
        f"(**{sar_row['runtime_sec']:.3f}s**) run faster during evaluation. With a compact feature matrix and built-in "
        "tabular tree structure, HistGradientBoosting is straightforward to deploy and well suited for origin-safe 24-hour "
        "rolling forecasts."
    )

    # C. Hyperparameter Tuning
    st.subheader("C. Hyperparameter Tuning")
    tuning_display = tuning_df.copy()
    tuning_display["Setting Changed"] = tuning_display.apply(_describe_tuning_change, axis=1)
    tuning_display["Selected"] = tuning_display["selected"].map({True: "Yes", False: "No"})
    tuning_display = tuning_display[
        [
            "model_family",
            "config_id",
            "Setting Changed",
            "val_mae",
            "val_rmse",
            "val_wape",
            "Selected",
        ]
    ].rename(
        columns={
            "model_family": "Model Family",
            "config_id": "Configuration",
            "val_mae": "Validation MAE",
            "val_rmse": "Validation RMSE",
            "val_wape": "Validation WAPE",
        }
    )
    with st.expander(f"View {len(tuning_display)} validation-only tuning configurations", expanded=False):
        st.dataframe(
            tuning_display,
            hide_index=True,
            width="stretch",
            column_config={"Validation WAPE": st.column_config.NumberColumn(format="percent")},
        )

    # D. Rolling Forecast Methodology & E. Legitimate Forecast Inputs & Leakage Prevention
    m_c1, m_c2 = st.columns(2)
    with m_c1:
        st.subheader("D. Rolling Forecast Methodology")
        st.markdown(
            f"- Forecasts are generated for each of the **{TEST_DAYS} days** in the final holdout test period.\n"
            "- Each daily origin predicts the next **24 hours (`00:00–23:00`)**.\n"
            "- Only observations strictly before the forecast origin (`timestamp < 00:00:00`) are used.\n"
            "- Future actual demand is **never** used as an input.\n"
            "- The final test period is never used for hyperparameter tuning or model selection."
        )
    with m_c2:
        st.subheader("E. Legitimate Inputs & Leakage Prevention")
        st.markdown(
            "**Known at forecast origin:** hour of day, day of week, calendar month/seasonality, known holiday status, "
            "and historical demand strictly prior to the forecast origin.\n\n"
            "**Excluded future variables:** target-day temperature, feels-like temperature, humidity, wind speed, "
            "weather conditions, casual rentals, and registered rentals are excluded because they are unavailable at prediction time."
        )

    # F. Prediction Interval Evaluation
    st.subheader("F. Prediction Interval Evaluation")
    cov_table = metrics_df[
        [
            "model",
            "val_empirical_80pct_coverage",
            "test_empirical_80pct_coverage",
            "test_mean_hourly_width",
            "val_daily_80pct_coverage",
            "test_daily_80pct_coverage",
            "test_complete_24h_daily_coverage",
            "test_mean_daily_width",
        ]
    ].rename(
        columns={
            "model": "Model",
            "val_empirical_80pct_coverage": "Val Hourly Cov (80%)",
            "test_empirical_80pct_coverage": "Test Hourly Cov",
            "test_mean_hourly_width": "Mean Hourly Width",
            "val_daily_80pct_coverage": "Val Daily Cov (80%)",
            "test_daily_80pct_coverage": "Test Daily Cov (Matched Hrs)",
            "test_complete_24h_daily_coverage": "Test Daily Cov (24h Complete)",
            "test_mean_daily_width": "Mean Daily Width",
        }
    )
    st.dataframe(
        cov_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Val Hourly Cov (80%)": st.column_config.NumberColumn(format="percent"),
            "Test Hourly Cov": st.column_config.NumberColumn(format="percent"),
            "Val Daily Cov (80%)": st.column_config.NumberColumn(format="percent"),
            "Test Daily Cov (Matched Hrs)": st.column_config.NumberColumn(format="percent"),
            "Test Daily Cov (24h Complete)": st.column_config.NumberColumn(format="percent"),
        },
    )
    st.caption(
        "Intervals are empirical 10th–90th percentile estimates calibrated on validation residuals — not guaranteed probabilities. "
        + eval_summary.get("daily_interval_note", "")
    )

    # G. Explanation Validation
    st.subheader("G. Explanation Validation")
    st.markdown(
        "- **Model-faithful attribution:** HistGradientBoosting uses exact 8-group interventional Shapley attribution with additive reconciliation "
        "(`Baseline + Sum(Contributions) = Prediction`), whereas Seasonal Naive explains predictions via exact 7-day-prior observation lookup and missing-hour fallbacks.\n"
        "- **Daily & peak reasons:** Daily reasons aggregate hourly attributions (or prior-week lookup counts for baseline); peak reasons identify the strongest drivers at each of the top 3 predicted hours.\n"
        "- **Perturbation checks:** Temporarily shifting cited factors verifies whether predictions move in the direction stated by the explanation.\n"
        "- **Reliability vs. accuracy:** Explanation fidelity, stability, and consistency audit how faithfully explanations reflect model behavior — they are **not** forecast accuracy or predictive confidence."
    )

    with st.expander("Explanation Reliability Monitor (Fidelity, Stability & Cohort Consistency)", expanded=False):
        rel_key = st.selectbox(
            "Inspect validation reliability report",
            options=["ml_hgb", "ml_rf"],
            format_func=lambda k: MODEL_DISPLAY_NAMES[k],
            key="val_rel_model",
        )
        rel_report = get_cached_reliability_report(rel_key)
        if not rel_report["sufficient_evidence"]:
            st.warning(rel_report.get("reason", "Insufficient validation evidence."))
        else:
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.metric("Explanation Trust Score", f"{rel_report['trust_score']:.2f} / 100", border=True)
            with r2:
                st.metric("Fidelity (40%)", f"{rel_report['fidelity_score']:.2f} / 100", border=True)
            with r3:
                st.metric("Stability (35%)", f"{rel_report['stability_score']:.2f} / 100", border=True)
            with r4:
                st.metric("Consistency (25%)", f"{rel_report['consistency_score']:.2f} / 100", border=True)

            d1, d2 = st.columns(2)
            with d1:
                dims = ["Fidelity", "Stability", "Consistency"]
                vals = [
                    rel_report["fidelity_score"],
                    rel_report["stability_score"],
                    rel_report["consistency_score"],
                ]
                fig_radar = go.Figure(
                    data=go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=dims + [dims[0]],
                        fill="toself",
                        fillcolor="rgba(15, 118, 110, 0.20)",
                        line=dict(color=PALETTE["primary"], width=2.5),
                    )
                )
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False,
                    title="Validation Reliability Radar",
                    height=300,
                    margin=dict(l=30, r=30, t=40, b=20),
                )
                st.plotly_chart(fig_radar, width="stretch")

            with d2:
                st.markdown("**Cohort Consistency (Leave-One-Out)**")
                st.dataframe(
                    pd.DataFrame(rel_report["consistency_report"].cohort_details),
                    hide_index=True,
                    width="stretch",
                )

            st.markdown("**Feature-Level Reliability**")
            st.dataframe(
                rel_report["feature_reliability_df"][
                    ["Feature", "Contribution", "Fidelity", "Stability", "Reliability", "Assessment Note"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Computed strictly on held-out validation samples (`seed=42`, n={rel_report['sample_size']}, "
                f"{rel_report['perturbation_tests']} perturbation tests, {rel_report['runtime_sec']:.2f}s)."
            )

    # H. Additional Diagnostics (all collapsed expanders)
    st.subheader("H. Additional Diagnostics")
    with st.expander("Residuals, Actual vs. Predicted Scatter, Hourly Error Heatmap & 28-Day Backtest", expanded=False):
        diag_model = st.selectbox(
            "Select model for diagnostic plots",
            options=metrics_df["model_key"].tolist(),
            format_func=lambda k: MODEL_DISPLAY_NAMES[k],
            key="val_diag_model",
        )
        active_obs_preds = test_preds_df.loc[
            (test_preds_df["model_key"] == diag_model)
            & (test_preds_df["is_observed"].fillna(False))
        ].copy()
        daily_sub = daily_preds_df.loc[daily_preds_df["model_key"] == diag_model].copy()

        c1, c2 = st.columns(2)
        with c1:
            fig_res = px.histogram(
                active_obs_preds,
                x="residual",
                nbins=30,
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"residual": "Residual (Actual - Predicted)"},
                title=f"Hourly residual distribution ({MODEL_DISPLAY_NAMES[diag_model]})",
            )
            fig_res.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["danger"])
            fig_res.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_res, width="stretch")

        with c2:
            fig_scatter = px.scatter(
                active_obs_preds,
                x="actual_cnt",
                y="predicted_cnt",
                opacity=0.65,
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"actual_cnt": "Actual Rentals", "predicted_cnt": "Predicted Rentals"},
                title=f"Actual vs. predicted ({MODEL_DISPLAY_NAMES[diag_model]})",
            )
            max_axis = float(max(active_obs_preds["actual_cnt"].max(), active_obs_preds["predicted_cnt"].max()))
            fig_scatter.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=max_axis,
                y1=max_axis,
                line=dict(color=PALETTE["danger"], dash="dash"),
            )
            fig_scatter.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_scatter, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            hr_heat = error_by_hour_df.pivot(index="model", columns="hr", values="mae")
            fig_hr_err = px.imshow(
                hr_heat,
                labels=dict(x="Hour of Day", y="Model", color="Test MAE"),
                color_continuous_scale="YlOrRd",
                title="Hourly error (MAE) heatmap across models",
            )
            fig_hr_err.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_hr_err, width="stretch")

        with c4:
            fig_daily = go.Figure()
            fig_daily.add_trace(
                go.Scatter(
                    x=daily_sub["dteday"],
                    y=daily_sub["matched_daily_interval_high"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                )
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily_sub["dteday"],
                    y=daily_sub["matched_daily_interval_low"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(15, 118, 110, 0.14)",
                    name="Daily 80% Band (Matched Hrs)",
                )
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily_sub["dteday"],
                    y=daily_sub["matched_predicted_daily_cnt"],
                    mode="lines+markers",
                    name="Predicted (Matched Hrs)",
                    line=dict(color=PALETTE["primary"], width=2.5),
                )
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily_sub["dteday"],
                    y=daily_sub["actual_daily_cnt"],
                    mode="lines+markers",
                    name="Actual Daily",
                    line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                )
            )
            fig_daily.update_layout(
                title=f"28-day daily backtest ({MODEL_DISPLAY_NAMES[diag_model]})",
                xaxis_title="Test Date",
                yaxis_title="Daily Rentals",
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_daily, width="stretch")

        melted = baseline_comp_df.melt(
            id_vars=["model"],
            value_vars=["mae", "rmse"],
            var_name="Metric",
            value_name="Error (Rentals)",
        )
        fig_err = px.bar(
            melted,
            x="model",
            y="Error (Rentals)",
            color="Metric",
            barmode="group",
            color_discrete_map={"mae": PALETTE["primary"], "rmse": PALETTE["secondary"]},
            title="28-day test error comparison (including 28d hourly average benchmark)",
        )
        fig_err.update_layout(height=300, xaxis_title="", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_err, width="stretch")

        st.download_button(
            label="Download full 28-day test predictions CSV",
            data=test_preds_df.to_csv(index=False).encode("utf-8"),
            file_name="bikeshare_28day_rolling_predictions.csv",
            mime="text/csv",
            icon=":material/table_view:",
        )

    with st.expander("Permutation Importance (Tabular ML Models Only)", expanded=False):
        st.caption(
            "Permutation importance evaluates the 24 tabular forecast features used by **HistGradientBoosting (ML)** "
            "and **Random Forest (ML)**. **Classical Seasonal AR** (univariate trailing seasonal baseline + AR residual lags) "
            "and **Seasonal Naive** (direct 7-day-prior lookup) do not use a tabular feature matrix."
        )
        imp_model = st.selectbox(
            "Permutation importance model",
            options=["ml_hgb", "ml_rf"],
            format_func=lambda k: MODEL_DISPLAY_NAMES[k],
            key="val_imp_model",
        )
        imp_sub = global_imp_df.loc[global_imp_df["model_key"] == imp_model].head(10).copy()
        imp_sub["Feature Description"] = imp_sub["feature"].map(
            lambda f: FEATURE_PLAIN_NAMES.get(str(f), str(f))
        )
        fig_imp = px.bar(
            imp_sub.sort_values("importance_mae_increase"),
            x="importance_mae_increase",
            y="Feature Description",
            orientation="h",
            color_discrete_sequence=[PALETTE["secondary"]],
            labels={"importance_mae_increase": "Validation MAE Increase when Permuted"},
            title=f"Global validation permutation importance ({MODEL_DISPLAY_NAMES[imp_model]})",
        )
        fig_imp.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_imp, width="stretch")

    with st.expander("Segmented Breakdown (All 4 Models: Weekday/Weekend & Holiday)", expanded=False):
        seg_display = error_by_segment_df.copy()
        seg_display["segment_type"] = seg_display["segment_type"].replace(
            {"day_type": "Day Type", "holiday_status": "Holiday Status"}
        )
        seg_display = seg_display.rename(
            columns={
                "model": "Model",
                "segment_type": "Segment",
                "segment_value": "Group",
                "n_hours": "Observed Hours",
                "mae": "Test MAE",
                "rmse": "Test RMSE",
                "wape": "Test WAPE",
            }
        )[["Model", "Segment", "Group", "Observed Hours", "Test MAE", "Test RMSE", "Test WAPE"]]
        st.dataframe(
            seg_display,
            hide_index=True,
            width="stretch",
            column_config={"Test WAPE": st.column_config.NumberColumn(format="percent")},
        )
        st.caption(
            "Covers all 4 evaluated models across 670 observed test hours. "
            "Note: Holiday subgroup has only 23 observed test hours; avoid drawing strong conclusions from tiny groups."
        )

    with st.expander("Historical Exploratory Analysis (2011–2012 Demand Patterns)", expanded=False):
        obs_hist = hourly_df.loc[hourly_df["is_observed"]].copy()
        e1, e2 = st.columns(2)
        with e1:
            dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            heat_df = obs_hist.groupby(["dow", "hr"])["cnt"].mean().unstack(level="hr")
            heat_df.index = [dow_names[i] for i in heat_df.index]
            fig_heat = px.imshow(
                heat_df,
                labels=dict(x="Hour of Day", y="Day of Week", color="Avg Rentals"),
                color_continuous_scale="Teal",
                title="Hourly demand heatmap (2011–2012)",
            )
            fig_heat.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_heat, width="stretch")

        with e2:
            wk_df = obs_hist.groupby(["hr", "is_weekend"])["cnt"].mean().reset_index()
            wk_df["Day Type"] = wk_df["is_weekend"].map({0: "Weekday", 1: "Weekend"})
            fig_wk = px.line(
                wk_df,
                x="hr",
                y="cnt",
                color="Day Type",
                markers=True,
                color_discrete_map={"Weekday": PALETTE["primary"], "Weekend": PALETTE["accent"]},
                labels={"hr": "Hour of Day", "cnt": "Mean Rentals"},
                title="Weekday commute vs. weekend leisure profile",
            )
            fig_wk.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_wk, width="stretch")

        e3, e4 = st.columns(2)
        with e3:
            month_df = obs_hist.groupby("mnth")["cnt"].mean().reset_index()
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            month_df["Month"] = month_df["mnth"].map(lambda m: month_names[int(m) - 1])
            fig_mnth = px.bar(
                month_df,
                x="Month",
                y="cnt",
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"cnt": "Mean Hourly Rentals"},
                title="Monthly seasonality pattern",
            )
            fig_mnth.update_layout(height=310, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_mnth, width="stretch")

        with e4:
            daily_trend = obs_hist.groupby("date")["cnt"].sum().reset_index()
            daily_trend["7d Rolling Avg"] = daily_trend["cnt"].rolling(7, min_periods=1).mean()
            fig_tr = go.Figure()
            fig_tr.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["cnt"],
                    mode="lines",
                    name="Daily Total",
                    line=dict(color="rgba(148, 163, 184, 0.55)", width=1),
                )
            )
            fig_tr.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["7d Rolling Avg"],
                    mode="lines",
                    name="7-Day Rolling Avg",
                    line=dict(color=PALETTE["primary"], width=2.5),
                )
            )
            fig_tr.add_vline(
                x=splits.val_start_date.timestamp() * 1000,
                line_dash="dot",
                line_color=PALETTE["accent"],
                annotation_text="Validation Start",
            )
            fig_tr.add_vline(
                x=splits.test_start_date.timestamp() * 1000,
                line_dash="dash",
                line_color=PALETTE["danger"],
                annotation_text="Test Start",
            )
            fig_tr.update_layout(
                title="Daily rental trend & chronological splits",
                xaxis_title="Date",
                yaxis_title="Daily Rentals",
                height=310,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_tr, width="stretch")

    # I. Methodology and Limitations
    st.subheader("I. Methodology & Limitations")
    split_df = pd.DataFrame(
        [
            {"Dataset": "Training", "Period": f"{splits_meta['train_start']} to {splits_meta['train_end']}", "Purpose": "Model fitting"},
            {"Dataset": "Validation", "Period": f"{splits_meta['val_start']} to {splits_meta['val_end']}", "Purpose": "Tuning & model selection"},
            {"Dataset": "Holdout Test", "Period": f"{splits_meta['test_start']} to {splits_meta['test_end']}", "Purpose": "Independent final evaluation"},
        ]
    )
    st.dataframe(split_df, hide_index=True, width="stretch")

    missing_rows = (
        test_preds_df.loc[~test_preds_df["is_observed"].fillna(False), ["timestamp"]]
        .drop_duplicates()
        .sort_values("timestamp")
    )
    missing_note = (
        f" (Known missing test slots: {', '.join(str(x) for x in missing_rows['timestamp'].tolist())}; 670 of 672 hours observed.)"
        if not missing_rows.empty
        else ""
    )
    st.markdown(
        f"- **Genuine zeros vs. missing observations:** Recorded zero-rental hours stay `0.0`, while missing timestamps remain `NaN`, "
        f"are never converted into zero demand, and are excluded from scoring and historical lags{missing_note}.\n"
        "- **Historical scope:** Dataset covers **2011–2012** only and is a historical benchmark.\n"
        "- **Aggregate level:** Contains **citywide aggregate demand** rather than station-level dock or bike inventory.\n"
        "- **Future weather & holidays:** Future weather is unknown at forecast origin and excluded; public holiday observations are limited.\n"
        "- **Generalization:** Historical backtest performance does not guarantee future real-world accuracy."
    )


def main() -> None:
    try:
        _, hourly_df, holidays, splits = load_dataset_and_splits()
        models = load_trained_models()
        artifacts = load_evaluation_artifacts()
    except Exception as exc:
        st.error(
            f"Unable to load dataset or trained artifacts: {exc}\n\n"
            "Run `python -m src.train` followed by `python -m src.evaluation`."
        )
        st.stop()

    tab_forecast, tab_validation = st.tabs(
        ["Forecast & Daily Plan", "Model Performance & Validation"],
        on_change="rerun",
    )

    if tab_forecast.open:
        with tab_forecast:
            _render_forecast_tab(
                hourly_df=hourly_df,
                holidays=holidays,
                splits=splits,
                models=models,
                metrics_df=artifacts["metrics_df"],
                background_df=artifacts["background_df"],
            )

    if tab_validation.open:
        with tab_validation:
            _render_validation_tab(
                hourly_df=hourly_df,
                splits=splits,
                artifacts=artifacts,
            )


if __name__ == "__main__":
    main()
