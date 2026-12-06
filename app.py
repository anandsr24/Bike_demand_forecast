"""BikeShare AI — Enterprise 24-Hour Demand Forecasting & Reliability Platform."""

from __future__ import annotations

import json
from typing import Any
import numpy as np
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ACTIVE_MODEL_KEYS, MODEL_DISPLAY_NAMES, MODELS_DIR, OUTPUTS_DIR, TEST_DAYS, VAL_DAYS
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
    compute_ml_shapley_contributions,
    explain_daily_demand,
    explain_model_prediction,
    extract_top_peak_hours,
    run_interactive_perturbation,
    validate_explanation_fidelity,
)
from src.feature_engineering import FEATURE_COLUMNS, build_feature_matrix_over_dates
from src.forecasting import generate_24h_forecast, simulate_what_if_forecast
from src.recommendations import generate_operator_recommendations

st.set_page_config(
    page_title="BikeShare AI — Demand Forecasting",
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
    """Compute and cache 24h forecast, uncertainty, peaks, and recommendations."""
    _, hourly_df, holidays, splits = load_dataset_and_splits()
    models = load_trained_models()
    artifacts = load_evaluation_artifacts()

    target_ts = pd.Timestamp(date_str).normalize()
    is_future_forecast = target_ts > splits.test_end_date
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]

    forecast_res = generate_24h_forecast(
        history_df=avail_history,
        forecast_origin=target_ts,
        model_key=model_key,
        model_obj=models[model_key],
        holiday_dates=holidays,
    )
    actual_day_df = (
        None if is_future_forecast else hourly_df.loc[hourly_df["date"] == target_ts].copy()
    )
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
    return {
        "forecast_res": forecast_res,
        "actual_day_df": actual_day_df,
        "uncertainty_info": uncertainty_info,
        "daily_summary": daily_summary,
        "peaks": peaks,
        "recommendations": recommendations,
    }


@st.cache_data(max_entries=64)
def get_cached_hour_xai(date_str: str, model_key: str, selected_hr: int) -> tuple[dict[str, Any], Any]:
    """Compute and cache local hour explanation and perturbation fidelity check."""
    _, hourly_df, holidays, _ = load_dataset_and_splits()
    models = load_trained_models()
    artifacts = load_evaluation_artifacts()
    bundle = get_cached_forecast_bundle(date_str, model_key)

    target_ts = pd.Timestamp(date_str).normalize()
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]
    model_explanation = explain_model_prediction(
        bundle["forecast_res"],
        avail_history,
        model_obj=models[model_key],
        background_df=artifacts["background_df"],
        target_hour=selected_hr,
    )
    fidelity_result = validate_explanation_fidelity(
        bundle["forecast_res"],
        avail_history,
        model_obj=models[model_key],
        holiday_dates=holidays,
    )
    return model_explanation, fidelity_result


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


def _build_24h_chart(
    forecast_df: pd.DataFrame,
    actual_df: pd.DataFrame | None,
    model_name: str,
    scenario_df: pd.DataFrame | None = None,
) -> go.Figure:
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
            name="Empirical 80% Band (Val Residuals)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["hr"],
            y=forecast_df["predicted_cnt"],
            mode="lines+markers",
            name=f"Baseline Forecast ({model_name})",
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
        obs_actual = (
            actual_df.loc[actual_df["is_observed"]]
            if "is_observed" in actual_df.columns
            else actual_df
        )
        if not obs_actual.empty:
            fig.add_trace(
                go.Scatter(
                    x=obs_actual["hr"],
                    y=obs_actual["cnt"],
                    mode="lines+markers",
                    name="Actual Recorded Rentals",
                    line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                    marker=dict(size=5, symbol="diamond"),
                )
            )

    fig.update_layout(
        xaxis_title="Hour of Day (00:00 – 23:00)",
        yaxis_title="Bike Rentals (Count)",
        xaxis=dict(tickmode="linear", tick0=0, dtick=2),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=35, b=10),
        height=390,
    )
    return fig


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

    metrics_df: pd.DataFrame = artifacts["metrics_df"]
    tuning_df: pd.DataFrame = artifacts["tuning_df"]
    test_preds_df: pd.DataFrame = artifacts["test_preds_df"]
    daily_preds_df: pd.DataFrame = artifacts["daily_preds_df"]
    error_by_hour_df: pd.DataFrame = artifacts["error_by_hour_df"]
    error_by_segment_df: pd.DataFrame = artifacts["error_by_segment_df"]
    baseline_comp_df: pd.DataFrame = artifacts["baseline_comp_df"]
    global_imp_df: pd.DataFrame = artifacts["global_imp_df"]
    uncertainty_stats: dict[str, Any] = artifacts["uncertainty_stats"]
    metadata: dict[str, Any] = artifacts["metadata"]
    background_df: pd.DataFrame = artifacts["background_df"]
    eval_summary: dict[str, Any] = artifacts["eval_summary"]

    min_selectable = splits.test_start_date.date()
    max_selectable = (splits.test_end_date + pd.Timedelta(days=1)).date()

    # --- Sidebar Controls ---
    with st.sidebar:
        st.markdown("## :material/directions_bike: BikeShare AI")
        st.caption(
            f"Historical dataset: UCI 2011–2012 · Artifact v{metadata.get('artifact_version', '2.0.0')}"
        )

        selected_date = st.date_input(
            "Target forecast date",
            value=max_selectable,
            min_value=min_selectable,
            max_value=max_selectable,
            help=(
                "2013-01-01 is tomorrow right after dataset end (future forecast mode). "
                "2012-12-04 to 2012-12-31 are reserved holdout test days with recorded actuals."
            ),
        )

        selected_model_key = st.selectbox(
            "Forecasting model",
            options=list(ACTIVE_MODEL_KEYS),
            format_func=lambda k: MODEL_DISPLAY_NAMES[k],
            help="Updates forecasts, peak hours, explanations, uncertainty, and recommendations.",
        )

        st.markdown("### Evaluation Reference")
        st.caption(
            f"**Selected best (validation):** {eval_summary['best_model_name']}\n\n"
            f"**Test window:** {splits.test_start_date.strftime('%Y-%m-%d')} to "
            f"{splits.test_end_date.strftime('%Y-%m-%d')} ({TEST_DAYS} days)\n\n"
            "**Weather policy:** Future target-day weather excluded at forecast origin."
        )

    target_ts = pd.Timestamp(selected_date).normalize()
    date_str = target_ts.strftime("%Y-%m-%d")
    is_future_forecast = target_ts > splits.test_end_date
    avail_history = hourly_df.loc[hourly_df["timestamp"] < target_ts]

    # --- Cached Leakage-Safe Forecast Bundle ---
    with st.spinner("Loading leakage-safe 24-hour forecast..."):
        bundle = get_cached_forecast_bundle(date_str, selected_model_key)
        forecast_res = bundle["forecast_res"]
        actual_day_df = bundle["actual_day_df"]
        uncertainty_info = bundle["uncertainty_info"]
        daily_summary = bundle["daily_summary"]
        peaks = bundle["peaks"]
        recommendations = bundle["recommendations"]

    active_model_row = metrics_df.loc[metrics_df["model_key"] == selected_model_key].iloc[0]

    # Prepare CSV download in sidebar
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

    with st.sidebar:
        st.download_button(
            label=f"Download 24h CSV ({target_ts.strftime('%Y-%m-%d')})",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"bikeshare_forecast_{target_ts.strftime('%Y%m%d')}_{selected_model_key}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    # --- Header ---
    st.title("BikeShare AI — Demand forecasting platform")
    h_col1, h_col2 = st.columns([2, 3])
    with h_col1:
        if is_future_forecast:
            st.badge(
                f"Future forecast mode · {target_ts.strftime('%Y-%m-%d')} (no actuals yet)",
                icon=":material/upcoming:",
                color="blue",
            )
        else:
            st.badge(
                f"Historical backtesting mode · {target_ts.strftime('%Y-%m-%d')}",
                icon=":material/history:",
                color="green",
            )
    with h_col2:
        st.caption(
            f"Forecast origin: `{forecast_res.forecast_origin.strftime('%Y-%m-%d 00:00')}` · "
            f"Active model: **{forecast_res.model_name}** · Historical UCI 2011–2012 system data"
        )

    # --- Six Top-Level Sections ---
    tab_overview, tab_xai, tab_monitor, tab_lab, tab_insights, tab_reliability = st.tabs(
        [
            "1. Overview",
            "2. Explainable AI",
            "3. Explanation Reliability Monitor",
            "4. Model Lab",
            "5. Demand Insights",
            "6. Model Reliability",
        ],
        on_change="rerun",
    )

    # =========================================================================
    # SECTION 1: OVERVIEW
    # =========================================================================
    if tab_overview.open:
        with tab_overview:
            with st.container(horizontal=True):
                st.metric(
                    "Daily predicted demand",
                    f"{daily_summary['predicted_total']:,.0f}",
                    f"{daily_summary['pct_change']:+.1f}% vs benchmark",
                    border=True,
                )
                st.metric(
                    "Peak hour",
                    peaks[0]["hour_label"],
                    f"{peaks[0]['predicted_cnt']:.0f} bikes/hr",
                    border=True,
                )
                st.metric(
                    "Historical eval MAE (28d test)",
                    f"{active_model_row['mae']:.2f}",
                    f"Val MAE: {active_model_row['val_mae']:.2f}",
                    delta_color="off",
                    border=True,
                )
                st.metric(
                    "Historical eval RMSE (28d test)",
                    f"{active_model_row['rmse']:.2f}",
                    f"Val RMSE: {active_model_row['val_rmse']:.2f}",
                    delta_color="off",
                    border=True,
                )

            if daily_summary["actual_total"] is not None:
                actual_val = daily_summary["actual_total"]
                err_val = daily_summary["predicted_total"] - actual_val
                st.info(
                    f"**Backtest comparison ({target_ts.strftime('%Y-%m-%d')}):** "
                    f"Actual recorded demand was **{actual_val:,.0f}** bikes vs. predicted **{daily_summary['predicted_total']:,.0f}** "
                    f"(daily error: **{err_val:+,.0f}** bikes; validation-based 80% daily range: "
                    f"**{uncertainty_info['daily_low']:,.0f}–{uncertainty_info['daily_high']:,.0f}**).",
                    icon=":material/fact_check:",
                )
            else:
                st.caption(
                    f"Validation-based 80% daily prediction band: **{uncertainty_info['daily_low']:,.0f} – "
                    f"{uncertainty_info['daily_high']:,.0f}** bikes (width: {uncertainty_info['daily_interval_width']:,.0f})."
                )

            if uncertainty_info["has_warnings"]:
                for warn in uncertainty_info["ood_warnings"]:
                    st.warning(
                        f"**Uncertainty Warning — {warn['type']} ({warn['severity']}):** {warn['detail']}",
                        icon=":material/warning:",
                    )

            # What-If Scenario Simulator (forecast-time-known inputs only)
            with st.expander("What-If Scenario Simulator (forecast-time inputs only)", icon=":material/tune:"):
                st.caption(
                    "Simulate alternative forecast-time assumptions in memory without modifying historical data."
                )
                sim_c1, sim_c2, sim_c3 = st.columns(3)
                with sim_c1:
                    hol_opt = st.selectbox(
                        "Holiday status",
                        options=["Calendar default", "Force Public Holiday", "Force Non-Holiday"],
                    )
                with sim_c2:
                    dt_opt = st.selectbox(
                        "Day-type override",
                        options=["Calendar default", "Force Weekday", "Force Weekend"],
                    )
                with sim_c3:
                    scale_pct = st.slider(
                        "Recent demand regime adjustment (%)",
                        min_value=-30,
                        max_value=30,
                        value=0,
                        step=5,
                        help="Scales pre-origin historical demand counts to test sensitivity to higher/lower ridership momentum.",
                    )

                hol_override = (
                    True
                    if hol_opt == "Force Public Holiday"
                    else (False if hol_opt == "Force Non-Holiday" else None)
                )
                scenario_active = (
                    hol_override is not None or dt_opt != "Calendar default" or scale_pct != 0
                )
                scenario_res = None
                if scenario_active:
                    scenario_res = simulate_what_if_forecast(
                        history_df=avail_history,
                        forecast_origin=target_ts,
                        model_key=selected_model_key,
                        model_obj=models[selected_model_key],
                        holiday_dates=holidays,
                        holiday_override=hol_override,
                        day_type_override=dt_opt,
                        recent_demand_scale_pct=float(scale_pct),
                    )
                    scen_total = scenario_res.total_predicted
                    scen_diff = scen_total - daily_summary["predicted_total"]
                    scen_pct = (
                        (scen_diff / daily_summary["predicted_total"] * 100.0)
                        if daily_summary["predicted_total"] > 0
                        else 0.0
                    )
                    st.success(
                        f"Scenario daily total: **{scen_total:,.0f}** bikes "
                        f"(**{scen_diff:+,.0f}** / **{scen_pct:+.1f}%** vs baseline **{daily_summary['predicted_total']:,.0f}**).",
                        icon=":material/science:",
                    )

            with st.container(border=True):
                st.markdown(f"**24-hour demand forecast — {target_ts.strftime('%A, %Y-%m-%d')}**")
                fig_24h = _build_24h_chart(
                    forecast_res.forecast_df,
                    actual_day_df,
                    forecast_res.model_name,
                    scenario_df=scenario_res.forecast_df if scenario_res is not None else None,
                )
                st.plotly_chart(fig_24h, width="stretch")

            st.subheader("Top three peak hours")
            peak_cols = st.columns(3)
            for col, peak in zip(peak_cols, peaks):
                with col:
                    with st.container(border=True, height="stretch"):
                        st.markdown(f"**Peak #{peak['rank']} — {peak['hour_label']}**")
                        st.metric(
                            "Predicted hourly rentals",
                            f"{peak['predicted_cnt']:.0f}",
                            f"28d same-hour avg: {peak['historical_28d_avg']:.0f}",
                            delta_color="off",
                        )
                        st.write(peak["evidence"])
                        st.caption(f"Action: {peak['operational_suggestion']}")

            st.subheader("Operator recommendations")
            st.caption(
                "System-wide fleet guidance derived from aggregate predictions (the UCI dataset has no station-level inventories)."
            )
            rec_cols = st.columns(2)
            for idx, rec in enumerate(recommendations):
                with rec_cols[idx % 2]:
                    with st.container(border=True):
                        color = (
                            "red"
                            if rec["priority"] == "High"
                            else ("orange" if rec["priority"] == "Medium" else "blue")
                        )
                        st.markdown(f"**{rec['category']}** :{color}-badge[{rec['priority']} priority]")
                        st.write(rec["recommendation"])

    # =========================================================================
    # SECTION 2: EXPLAINABLE AI
    # =========================================================================
    if tab_xai.open:
        with tab_xai:
            default_peak_hr = int(peaks[0]["hr"])
            selected_hr = st.selectbox(
                "Select forecast hour to inspect locally",
                options=list(range(24)),
                index=default_peak_hr,
                format_func=lambda h: f"{h:02d}:00" + (" (Predicted Peak #1)" if h == default_peak_hr else ""),
            )

            model_explanation, fidelity_result = get_cached_hour_xai(
                date_str, selected_model_key, selected_hr
            )

            x_col1, x_col2 = st.columns([3, 2])
            with x_col1:
                with st.container(border=True, height="stretch"):
                    st.subheader("Local explanation & feature contributions")
                    st.write(daily_summary["plain_english"])
                    st.markdown(f"**{model_explanation['method_name']}**")
                    st.write(model_explanation["narrative"])

                    factors_df = model_explanation["factors_df"]
                    if selected_model_key in ("ml_hgb", "ml_rf"):
                        fig_contrib = px.bar(
                            factors_df.sort_values("Shapley Contribution (Bikes)"),
                            x="Shapley Contribution (Bikes)",
                            y="Feature Group",
                            orientation="h",
                            color="Effect Direction",
                            color_discrete_map={
                                "Increases forecast": PALETTE["primary"],
                                "Decreases forecast": PALETTE["danger"],
                            },
                            title=f"Additive Shapley contributions at {selected_hr:02d}:00",
                        )
                        fig_contrib.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_contrib, width="stretch")

                        recon = model_explanation["reconciliation"]
                        st.caption(
                            f"Additive reconciliation: Background baseline `{recon['baseline_expected']:.2f}` + "
                            f"Sum of Shapley contributions `{recon['sum_contributions']:+.2f}` = "
                            f"Model prediction `{recon['predicted_value']:.2f}` "
                            f"(error: `{recon['reconciliation_error']:.5f}`)."
                        )
                    elif selected_model_key == "classical_sar":
                        recon = model_explanation["reconciliation"]
                        st.caption(
                            f"Additive decomposition at {selected_hr:02d}:00: Seasonal baseline "
                            f"`{recon['baseline_expected']:.2f}` + AR(12) momentum "
                            f"`{recon['sum_contributions']:+.2f}` = `{recon['predicted_value']:.2f}` bikes."
                        )
                        st.dataframe(factors_df, hide_index=True)
                    else:
                        st.dataframe(factors_df, hide_index=True)

            with x_col2:
                with st.container(border=True, height="stretch"):
                    st.subheader("Global feature importance & fidelity")
                    if selected_model_key in ("ml_hgb", "ml_rf"):
                        imp_sub = global_imp_df.loc[
                            global_imp_df["model_key"] == selected_model_key
                        ].head(10)
                        fig_imp = px.bar(
                            imp_sub.sort_values("importance_mae_increase"),
                            x="importance_mae_increase",
                            y="feature",
                            orientation="h",
                            color_discrete_sequence=[PALETTE["secondary"]],
                            labels={
                                "importance_mae_increase": "Validation MAE Increase when Permuted",
                                "feature": "Feature",
                            },
                            title=f"Global validation permutation importance ({forecast_res.model_name})",
                        )
                        fig_imp.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_imp, width="stretch")
                    else:
                        st.info(
                            f"{forecast_res.model_name} is a non-tabular time-series model and does not "
                            "use tree-based global feature importances; see the local decomposition table on the left.",
                            icon=":material/info:",
                        )

                    st.markdown("**Explanation fidelity perturbation test**")
                    if fidelity_result.passed:
                        st.success(fidelity_result.summary, icon=":material/verified:")
                    else:
                        st.error(fidelity_result.summary, icon=":material/error:")
                    st.caption(
                        f"Factor tested: **{fidelity_result.tested_factor}** · "
                        f"{fidelity_result.perturbation_description} · "
                        f"Δ `{fidelity_result.delta:+.2f}` ({fidelity_result.expected_direction})"
                    )

    # =========================================================================
    # SECTION 3: MODEL LAB
    # =========================================================================
    if tab_lab.open:
        with tab_lab:
            st.subheader("Validation vs. final 28-day test comparison")
            lab_table = metrics_df[
                [
                    "model",
                    "val_mae",
                    "val_rmse",
                    "val_wape",
                    "mae",
                    "rmse",
                    "wape",
                    "runtime_sec",
                    "is_best_model",
                ]
            ].rename(
                columns={
                    "model": "Model",
                    "val_mae": "Val MAE",
                    "val_rmse": "Val RMSE",
                    "val_wape": "Val WAPE",
                    "mae": "Test MAE",
                    "rmse": "Test RMSE",
                    "wape": "Test WAPE",
                    "runtime_sec": "Eval Runtime (s)",
                    "is_best_model": "Selected Best",
                }
            )
            st.dataframe(
                lab_table,
                hide_index=True,
                column_config={
                    "Val WAPE": st.column_config.NumberColumn(format="percent"),
                    "Test WAPE": st.column_config.NumberColumn(format="percent"),
                },
            )
            st.caption(eval_summary["selection_rationale"])

            l_col1, l_col2 = st.columns(2)
            with l_col1:
                with st.container(border=True):
                    melted = baseline_comp_df.melt(
                        id_vars=["model"],
                        value_vars=["mae", "rmse"],
                        var_name="Metric",
                        value_name="Error (Bikes)",
                    )
                    fig_err = px.bar(
                        melted,
                        x="model",
                        y="Error (Bikes)",
                        color="Metric",
                        barmode="group",
                        color_discrete_map={"mae": PALETTE["primary"], "rmse": PALETTE["secondary"]},
                        title="28-day test error comparison (including simple 28d hourly benchmark)",
                    )
                    fig_err.update_layout(height=340, xaxis_title="", margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_err, width="stretch")

            with l_col2:
                with st.container(border=True):
                    fig_tradeoff = px.scatter(
                        metrics_df,
                        x="runtime_sec",
                        y="rmse",
                        size="mae",
                        color="model",
                        text="model",
                        labels={"runtime_sec": "28-Day Eval Runtime (seconds)", "rmse": "Test RMSE (Bikes)"},
                        title="Accuracy vs. runtime trade-off",
                    )
                    fig_tradeoff.update_traces(textposition="top center")
                    fig_tradeoff.update_layout(
                        height=340, showlegend=False, margin=dict(l=10, r=10, t=40, b=10)
                    )
                    st.plotly_chart(fig_tradeoff, width="stretch")

            with st.expander("Hyperparameter configurations & chronological validation tuning results"):
                st.caption(
                    f"All {len(tuning_df)} candidate configurations were evaluated strictly on "
                    f"validation dates {metadata['splits']['val_start']} to {metadata['splits']['val_end']}."
                )
                st.dataframe(tuning_df, hide_index=True)

            st.download_button(
                label="Download full 28-day rolling test predictions CSV (all 4 models)",
                data=test_preds_df.to_csv(index=False).encode("utf-8"),
                file_name="bikeshare_28day_rolling_predictions.csv",
                mime="text/csv",
                icon=":material/table_view:",
            )

    # =========================================================================
    # SECTION 4: DEMAND INSIGHTS
    # =========================================================================
    if tab_insights.open:
        with tab_insights:
            obs_hist = hourly_df.loc[hourly_df["is_observed"]].copy()

            i_col1, i_col2 = st.columns(2)
            with i_col1:
                with st.container(border=True):
                    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                    heat_df = obs_hist.groupby(["dow", "hr"])["cnt"].mean().unstack(level="hr")
                    heat_df.index = [dow_names[i] for i in heat_df.index]
                    fig_heat = px.imshow(
                        heat_df,
                        labels=dict(x="Hour of Day", y="Day of Week", color="Avg Rentals"),
                        color_continuous_scale="Teal",
                        title="Hourly demand heatmap (2011–2012)",
                    )
                    fig_heat.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_heat, width="stretch")

            with i_col2:
                with st.container(border=True):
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
                    fig_wk.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_wk, width="stretch")

            i_col3, i_col4 = st.columns(2)
            with i_col3:
                with st.container(border=True):
                    month_df = obs_hist.groupby("mnth")["cnt"].mean().reset_index()
                    month_names = [
                        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
                    ]
                    month_df["Month"] = month_df["mnth"].map(lambda m: month_names[int(m) - 1])
                    fig_mnth = px.bar(
                        month_df,
                        x="Month",
                        y="cnt",
                        color_discrete_sequence=[PALETTE["primary"]],
                        labels={"cnt": "Mean Hourly Rentals"},
                        title="Monthly seasonality pattern",
                    )
                    fig_mnth.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_mnth, width="stretch")

            with i_col4:
                with st.container(border=True):
                    daily_peak_hours = (
                        obs_hist.sort_values(["dteday", "cnt"], ascending=[True, False])
                        .groupby("dteday")
                        .first()["hr"]
                        .value_counts()
                        .sort_index()
                        .reset_index()
                    )
                    daily_peak_hours.columns = ["Hour of Day", "Days Ranked #1 Peak"]
                    fig_pk = px.bar(
                        daily_peak_hours,
                        x="Hour of Day",
                        y="Days Ranked #1 Peak",
                        color_discrete_sequence=[PALETTE["secondary"]],
                        title="Peak-hour frequency distribution (2011–2012)",
                    )
                    fig_pk.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_pk, width="stretch")

            with st.container(border=True):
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
                        name="7-Day Rolling Average",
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
                    annotation_text="28-Day Test Start",
                )
                fig_tr.update_layout(
                    title="Daily bike rental trend & chronological splits",
                    xaxis_title="Date",
                    yaxis_title="Daily Rentals",
                    height=340,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_tr, width="stretch")

    # =========================================================================
    # SECTION 5: MODEL RELIABILITY
    # =========================================================================
    if tab_reliability.open:
        with tab_reliability:
            st.subheader("Empirical interval coverage & width (validation vs. test)")
            cov_table = metrics_df[
                [
                    "model",
                    "val_empirical_80pct_coverage",
                    "test_empirical_80pct_coverage",
                    "test_mean_hourly_width",
                    "val_daily_80pct_coverage",
                    "test_daily_80pct_coverage",
                    "test_mean_daily_width",
                ]
            ].rename(
                columns={
                    "model": "Model",
                    "val_empirical_80pct_coverage": "Val Hourly Cov (80% nom.)",
                    "test_empirical_80pct_coverage": "Test Hourly Cov",
                    "test_mean_hourly_width": "Mean Hourly Width",
                    "val_daily_80pct_coverage": "Val Daily Cov (80% nom.)",
                    "test_daily_80pct_coverage": "Test Daily Cov",
                    "test_mean_daily_width": "Mean Daily Width",
                }
            )
            st.dataframe(
                cov_table,
                hide_index=True,
                column_config={
                    "Val Hourly Cov (80% nom.)": st.column_config.NumberColumn(format="percent"),
                    "Test Hourly Cov": st.column_config.NumberColumn(format="percent"),
                    "Val Daily Cov (80% nom.)": st.column_config.NumberColumn(format="percent"),
                    "Test Daily Cov": st.column_config.NumberColumn(format="percent"),
                },
            )
            st.caption(
                "Intervals are derived from 10th–90th percentile validation residuals (80% nominal). "
                "They represent empirical error spread—not model confidence—and are not guaranteed calibrated during rare holidays or weather shocks. "
                + eval_summary.get("daily_interval_note", "")
            )

            r_col1, r_col2 = st.columns(2)
            active_obs_preds = test_preds_df.loc[
                (test_preds_df["model_key"] == selected_model_key)
                & (test_preds_df["is_observed"].fillna(False))
            ].copy()

            with r_col1:
                with st.container(border=True):
                    daily_sub = daily_preds_df.loc[
                        daily_preds_df["model_key"] == selected_model_key
                    ].copy()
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
                        title=f"28-day daily demand backtest ({forecast_res.model_name})",
                        xaxis_title="Test Date",
                        yaxis_title="Daily Rentals",
                        height=340,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_daily, width="stretch")

            with r_col2:
                with st.container(border=True):
                    fig_res = px.histogram(
                        active_obs_preds,
                        x="residual",
                        nbins=30,
                        color_discrete_sequence=[PALETTE["primary"]],
                        labels={"residual": "Residual (Actual - Predicted)"},
                        title=f"Hourly residual distribution ({forecast_res.model_name})",
                    )
                    fig_res.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["danger"])
                    fig_res.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_res, width="stretch")

            r_col3, r_col4 = st.columns(2)
            with r_col3:
                with st.container(border=True):
                    hr_heat = error_by_hour_df.pivot(index="model", columns="hr", values="mae")
                    fig_hr_err = px.imshow(
                        hr_heat,
                        labels=dict(x="Hour of Day", y="Model", color="Test MAE"),
                        color_continuous_scale="YlOrRd",
                        title="Hourly error (MAE) heatmap across models",
                    )
                    fig_hr_err.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_hr_err, width="stretch")

            with r_col4:
                with st.container(border=True):
                    fig_scatter = px.scatter(
                        active_obs_preds,
                        x="actual_cnt",
                        y="predicted_cnt",
                        opacity=0.65,
                        color_discrete_sequence=[PALETTE["primary"]],
                        labels={"actual_cnt": "Actual Hourly Rentals", "predicted_cnt": "Predicted Hourly Rentals"},
                        title=f"Actual vs. predicted hourly rentals ({forecast_res.model_name})",
                    )
                    max_axis = float(
                        max(active_obs_preds["actual_cnt"].max(), active_obs_preds["predicted_cnt"].max())
                    )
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

            st.subheader("Segmented error breakdown (weekday/weekend & holiday/ordinary)")
            seg_display = error_by_segment_df.rename(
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
                column_config={"Test WAPE": st.column_config.NumberColumn(format="percent")},
            )

            with st.expander("Leakage safeguards & chronological audit summary"):
                st.markdown(
                    f"""
                    - **Forecast-origin isolation:** `generate_24h_forecast` truncates history strictly to `timestamp < forecast_origin` (`00:00:00` of target day) before building lags or running any model.
                    - **No future weather or sub-counts:** `temp`, `atemp`, `hum`, `windspeed`, `weathersit`, `casual`, `registered`, and `cnt` on the target day are excluded from all forecast inputs.
                    - **Chronological splits:** Train `{metadata['splits']['train_start']}`–`{metadata['splits']['train_end']}`, Validation `{metadata['splits']['val_start']}`–`{metadata['splits']['val_end']}`, Holdout Test `{metadata['splits']['test_start']}`–`{metadata['splits']['test_end']}`.
                    - **No test-set tuning:** Hyperparameters, model selection, and residual intervals were finalized strictly on the validation window before touching the 28-day test set.
                    """
                )

    # =========================================================================
    # SECTION 3: EXPLANATION RELIABILITY MONITOR
    # =========================================================================
    if tab_monitor.open:
        with tab_monitor:
            st.header("Explanation Reliability Monitor")
            st.caption(
                "Measures whether the active model's feature attributions are faithful, perturbation-stable, "
                "and consistent across held-out validation examples (2012-11-06 to 2012-12-03)."
            )

            with st.spinner("Computing cached validation explanation reliability metrics..."):
                rel_report = get_cached_reliability_report(selected_model_key)

            # --- Section 1: Overall Explanation Trust Score ---
            st.subheader("1. Overall explanation trust score")
            if not rel_report["sufficient_evidence"]:
                st.warning(
                    f"**Status: {rel_report['status']}** — {rel_report['reason']}",
                    icon=":material/info:",
                )
                st.info(
                    "Select **HistGradientBoosting (ML)** or **Random Forest (ML)** in the sidebar "
                    "to evaluate tabular Shapley explanation fidelity, stability, validation consistency, "
                    "and run the interactive perturbation lab.",
                    icon=":material/tune:",
                )
            else:
                trust_val = float(rel_report["trust_score"])
                trust_cat = rel_report["trust_category"]
                badge_color = (
                    "green"
                    if trust_val >= 85.0
                    else ("blue" if trust_val >= 70.0 else ("orange" if trust_val >= 50.0 else "red"))
                )

                with st.container(horizontal=True):
                    st.metric(
                        "Explanation Trust Score",
                        f"{trust_val:.1f} / 100",
                        trust_cat,
                        delta_color="off",
                        border=True,
                    )
                    st.metric(
                        "Fidelity (40% weight)",
                        f"{rel_report['fidelity_score']:.1f} / 100",
                        f"Mean Δ err: {rel_report['fidelity_report'].mean_prediction_change_error:.1f} bikes",
                        delta_color="off",
                        border=True,
                    )
                    st.metric(
                        "Stability (35% weight)",
                        f"{rel_report['stability_score']:.1f} / 100",
                        f"Mean cosine sim: {rel_report['stability_report'].mean_cosine_similarity:.4f}",
                        delta_color="off",
                        border=True,
                    )
                    st.metric(
                        "Validation Consistency (25% weight)",
                        f"{rel_report['consistency_score']:.1f} / 100",
                        f"{rel_report['consistency_report'].cohort_count} cohorts",
                        delta_color="off",
                        border=True,
                    )

                st.markdown(f":{badge_color}-badge[{trust_cat}] &nbsp; Formula: `0.40 × Fidelity + 0.35 × Stability + 0.25 × Validation Consistency`")
                st.info(
                    "**Important Distinction:** The Explanation Trust Score measures reliability of the explanation "
                    "method itself—it is **NOT** forecast accuracy, the probability that a prediction is correct, "
                    "the probability that an explanation is true, or a causal confidence score.",
                    icon=":material/verified_user:",
                )

                # --- Section 2: Reliability Breakdown ---
                st.subheader("2. Reliability breakdown")
                b_col1, b_col2 = st.columns([1, 1])
                with b_col1:
                    with st.container(border=True, height="stretch"):
                        st.markdown("**Dimension scores (0–100)**")
                        st.write(f"**Fidelity:** {rel_report['fidelity_score']:.1f} / 100")
                        st.progress(int(round(rel_report["fidelity_score"])))
                        st.write(f"**Stability:** {rel_report['stability_score']:.1f} / 100")
                        st.progress(int(round(rel_report["stability_score"])))
                        st.write(f"**Validation Consistency:** {rel_report['consistency_score']:.1f} / 100")
                        st.progress(int(round(rel_report["consistency_score"])))

                        with st.expander("View validation cohort consistency breakdown"):
                            st.dataframe(
                                pd.DataFrame(rel_report["consistency_report"].cohort_details),
                                hide_index=True,
                            )

                with b_col2:
                    with st.container(border=True, height="stretch"):
                        dims = ["Fidelity", "Stability", "Validation Consistency"]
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
                                name=forecast_res.model_name,
                            )
                        )
                        fig_radar.update_layout(
                            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                            showlegend=False,
                            title="Three-dimension reliability radar",
                            height=320,
                            margin=dict(l=30, r=30, t=45, b=20),
                        )
                        st.plotly_chart(fig_radar, width="stretch")

                # --- Section 3: Feature Reliability ---
                st.subheader("3. Feature-level reliability")
                feat_rel_df: pd.DataFrame = rel_report["feature_reliability_df"]
                unstable_feats = feat_rel_df.loc[feat_rel_df["Reliability"] != "Reliable", "Feature"].tolist()
                if unstable_feats:
                    st.caption(
                        f"Features showing perturbation or cross-split sensitivity: **{', '.join(unstable_feats)}**."
                    )

                f_col1, f_col2 = st.columns([2, 3])
                with f_col1:
                    with st.container(border=True, height="stretch"):
                        fig_frel = px.bar(
                            feat_rel_df.sort_values("Mean |Contribution|"),
                            x="Mean |Contribution|",
                            y="Feature",
                            orientation="h",
                            color="Reliability",
                            color_discrete_map={
                                "Reliable": PALETTE["primary"],
                                "Moderate (Sensitive)": PALETTE["accent"],
                                "Sensitive / Unstable": PALETTE["danger"],
                            },
                            title="Validation contribution magnitude & reliability",
                        )
                        fig_frel.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_frel, width="stretch")

                with f_col2:
                    with st.container(border=True, height="stretch"):
                        display_rel_cols = ["Feature", "Contribution", "Fidelity", "Stability", "Reliability", "Assessment Note"]
                        st.dataframe(
                            feat_rel_df[display_rel_cols],
                            hide_index=True,
                        )
                        st.caption(
                            "Features are evaluated by perturbation fidelity and stability, never penalized for small contribution size."
                        )

                # --- Section 4: Interactive Perturbation Lab ---
                st.subheader("4. Interactive perturbation lab — Test How Much You Can Trust This Explanation")
                st.caption(
                    "Diagnostic perturbation on a temporary copy of the selected forecast hour — "
                    "not a real-world causal simulation. Historical data and saved model artifacts remain untouched."
                )

                default_hr = int(peaks[0]["hr"])
                lab_c1, lab_c2 = st.columns([1, 2])
                with lab_c1:
                    lab_hr = st.selectbox(
                        "1. Select forecast hour",
                        options=list(range(24)),
                        index=default_hr,
                        format_func=lambda h: f"{h:02d}:00" + (" (Peak #1)" if h == default_hr else ""),
                        key="reliability_lab_hr",
                    )

                hour_row_df = forecast_res.forecast_df.loc[
                    forecast_res.forecast_df["hr"] == lab_hr, list(FEATURE_COLUMNS)
                ].iloc[[0]].copy()
                orig_hour_pred = float(forecast_res.forecast_df.loc[forecast_res.forecast_df["hr"] == lab_hr, "predicted_cnt"].iloc[0])
                orig_shap_df, _, _, _ = compute_ml_shapley_contributions(
                    models[selected_model_key], hour_row_df, background_df, n_bg=15
                )
                top3_factors = orig_shap_df.head(3)

                with lab_c2:
                    st.markdown(
                        f"**Original prediction at {lab_hr:02d}:00:** `{orig_hour_pred:.1f}` bikes · "
                        "**Top 3 explanatory groups:** "
                        + " | ".join(
                            f"{r.factor} ({r.contribution:+.1f})"
                            for r in top3_factors.itertuples(index=False)
                        )
                    )

                p_col1, p_col2 = st.columns([1, 1])
                pert_keys = list(INTERACTIVE_PERTURBATION_SPECS.keys())
                with p_col1:
                    chosen_feat = st.selectbox(
                        "2. Select feature to perturb",
                        options=pert_keys,
                        format_func=lambda k: INTERACTIVE_PERTURBATION_SPECS[k]["label"],
                        key="reliability_pert_feat",
                    )

                spec = INTERACTIVE_PERTURBATION_SPECS[chosen_feat]
                with p_col2:
                    if spec["kind"] == "numeric":
                        curr_v = float(np.clip(float(hour_row_df[chosen_feat].iloc[0]), spec["min_val"], spec["max_val"]))
                        new_val = st.slider(
                            f"3. Adjust {chosen_feat} (current: {curr_v:.1f})",
                            min_value=float(spec["min_val"]),
                            max_value=float(spec["max_val"]),
                            value=curr_v,
                            step=float(spec["step"]),
                            key=f"reliability_slider_{chosen_feat}_{lab_hr}",
                        )
                    else:
                        opts = spec["options"]
                        curr_c = int(hour_row_df[chosen_feat].iloc[0])
                        opt_keys = list(opts.keys())
                        new_val = st.selectbox(
                            f"3. Select {chosen_feat} (current: {opts.get(curr_c, curr_c)})",
                            options=opt_keys,
                            index=opt_keys.index(curr_c) if curr_c in opt_keys else 0,
                            format_func=lambda k: opts[k],
                            key=f"reliability_cat_{chosen_feat}_{lab_hr}",
                        )

                pert_res = run_interactive_perturbation(
                    ml_model=models[selected_model_key],
                    feature_row=hour_row_df,
                    background_df=background_df,
                    feature_name=chosen_feat,
                    new_value=new_val,
                    n_bg=15,
                )

                with st.container(horizontal=True):
                    st.metric("Original prediction", f"{pert_res.original_prediction:.1f}", border=True)
                    st.metric(
                        "Perturbed prediction",
                        f"{pert_res.perturbed_prediction:.1f}",
                        f"{pert_res.prediction_delta:+.1f} bikes",
                        border=True,
                    )
                    st.metric(
                        f"{pert_res.feature_group} contrib",
                        f"{pert_res.perturbed_group_contribution:+.1f}",
                        f"{pert_res.contribution_delta:+.1f} vs {pert_res.original_group_contribution:+.1f}",
                        border=True,
                    )
                    st.metric(
                        "Explanation similarity",
                        f"{pert_res.explanation_cosine_similarity:.4f}",
                        "Cosine similarity",
                        delta_color="off",
                        border=True,
                    )

                st.info(pert_res.assessment, icon=":material/science:")

                l_col1, l_col2 = st.columns([3, 2])
                with l_col1:
                    with st.container(border=True):
                        comp_melt = pert_res.comparison_df.melt(
                            id_vars=["Feature Group"],
                            value_vars=["Original Contribution", "Perturbed Contribution"],
                            var_name="State",
                            value_name="Shapley Contribution (Bikes)",
                        )
                        fig_pert_comp = px.bar(
                            comp_melt,
                            x="Shapley Contribution (Bikes)",
                            y="Feature Group",
                            color="State",
                            barmode="group",
                            orientation="h",
                            color_discrete_map={
                                "Original Contribution": PALETTE["secondary"],
                                "Perturbed Contribution": PALETTE["primary"],
                            },
                            title=f"Contribution comparison at {lab_hr:02d}:00",
                        )
                        fig_pert_comp.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_pert_comp, width="stretch")

                with l_col2:
                    with st.container(border=True):
                        st.dataframe(pert_res.comparison_df, hide_index=True)

                # --- Section 5: Methodology and Limitations ---
                st.subheader("5. Methodology and limitations")
                with st.container(border=True):
                    st.markdown(
                        f"""
                        - **Trust Score Formula:** `0.40 × Fidelity + 0.35 × Stability + 0.25 × Validation Consistency` (display categories: `85–100` High, `70–84` Good, `50–69` Moderate, `<50` Low — operational display labels, not calibrated probabilities).
                        - **Validation Data Used:** Strictly held-out chronological validation dates `{metadata['splits']['val_start']}` to `{metadata['splits']['val_end']}` (final 28-day test set `{metadata['splits']['test_start']}`–`{metadata['splits']['test_end']}` is never used).
                        - **Sample & Test Counts:** Evaluated deterministically (`seed=42`) across **`{rel_report['sample_size']}`** stratified validation examples and **`{rel_report['perturbation_tests']}`** total perturbation tests (runtime: `{rel_report['runtime_sec']:.2f}s`, cached).
                        - **Fidelity:** {rel_report['fidelity_report'].methodology}
                        - **Stability:** {rel_report['stability_report'].methodology}
                        - **Validation Consistency:** {rel_report['consistency_report'].methodology}
                        - **Limitations & Accuracy Distinction:** High explanation reliability means the Shapley explanation faithfully and consistently reflects what the model does, even if the forecast itself has prediction error from unmodeled weather or holidays.
                        """
                    )


if __name__ == "__main__":
    main()
