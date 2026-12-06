"""Dimension A: Explanation Fidelity evaluation (0-100 scale)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.core import ML_FEATURE_GROUPS, compute_ml_shapley_batch
from src.feature_engineering import FEATURE_COLUMNS


@dataclass(frozen=True)
class FidelityReport:
    """Measured explanation fidelity metrics on validation samples."""

    score: float
    perturbation_test_count: int
    mean_prediction_change_error: float
    mean_reconciliation_error: float
    directional_agreement_rate: float
    feature_fidelity: dict[str, float]
    methodology: str
    mean_single_group_diagnostic_diff: float = 0.0


def _apply_group_diagnostic_perturbation(row_df: pd.DataFrame, group_name: str) -> pd.DataFrame:
    """Create a physically valid diagnostic perturbation for a single feature group."""
    pert = row_df.copy()
    if group_name == "Previous Week Demand (7d & 14d ago)":
        pert["lag_168h"] = np.clip(pert["lag_168h"] * 1.15 + 10.0, 0.0, 1200.0)
        pert["lag_336h"] = np.clip(pert["lag_336h"] * 1.15 + 10.0, 0.0, 1200.0)
    elif group_name == "Recent 1-2 Day Demand (24h & 48h ago)":
        pert["lag_24h"] = np.clip(pert["lag_24h"] * 1.15 + 10.0, 0.0, 1200.0)
        pert["lag_48h"] = np.clip(pert["lag_48h"] * 1.15 + 10.0, 0.0, 1200.0)
    elif group_name == "Historical Same-Hour Pattern":
        pert["same_hour_7d_mean"] = np.clip(pert["same_hour_7d_mean"] * 1.15 + 8.0, 0.0, 1200.0)
        pert["same_hour_28d_mean"] = np.clip(pert["same_hour_28d_mean"] * 1.15 + 8.0, 0.0, 1200.0)
        pert["same_hour_daytype_28d_mean"] = np.clip(
            pert["same_hour_daytype_28d_mean"] * 1.15 + 8.0, 0.0, 1200.0
        )
        pert["same_hour_daytype_28d_std"] = np.clip(
            pert["same_hour_daytype_28d_std"] * 1.15 + 2.0, 0.0, 600.0
        )
    elif group_name == "Recent Overall Demand Level":
        pert["origin_last_24h_mean"] = np.clip(pert["origin_last_24h_mean"] * 1.15 + 8.0, 0.0, 1000.0)
        pert["origin_last_168h_mean"] = np.clip(pert["origin_last_168h_mean"] * 1.15 + 8.0, 0.0, 1000.0)
        pert["origin_last_3h_mean"] = np.clip(pert["origin_last_3h_mean"] * 1.15 + 8.0, 0.0, 1000.0)
    elif group_name == "Time of Day (Hour)":
        new_hr = (int(pert["hr"].iloc[0]) + 3) % 24
        pert["hr"] = new_hr
        pert["hr_sin"] = np.sin(2.0 * np.pi * new_hr / 24.0)
        pert["hr_cos"] = np.cos(2.0 * np.pi * new_hr / 24.0)
    elif group_name == "Day Type (Weekday vs Weekend)":
        currently_wknd = int(pert["is_weekend"].iloc[0]) == 1
        new_dow = 2 if currently_wknd else 5  # Wed vs Sat
        new_wknd = 0 if currently_wknd else 1
        pert["dow"] = new_dow
        pert["dow_sin"] = np.sin(2.0 * np.pi * new_dow / 7.0)
        pert["dow_cos"] = np.cos(2.0 * np.pi * new_dow / 7.0)
        pert["is_weekend"] = new_wknd
        pert["workingday"] = 1 if (new_wknd == 0 and int(pert["holiday"].iloc[0]) == 0) else 0
    elif group_name == "Month / Seasonality":
        new_mnth = ((int(pert["mnth"].iloc[0]) + 2) % 12) + 1
        pert["mnth"] = new_mnth
        pert["mnth_sin"] = np.sin(2.0 * np.pi * (new_mnth - 1) / 12.0)
        pert["mnth_cos"] = np.cos(2.0 * np.pi * (new_mnth - 1) / 12.0)
    elif group_name == "Public Holiday Status":
        new_hol = 0 if int(pert["holiday"].iloc[0]) == 1 else 1
        pert["holiday"] = new_hol
        pert["workingday"] = 1 if (int(pert["is_weekend"].iloc[0]) == 0 and new_hol == 0) else 0
    return pert


def evaluate_explanation_fidelity(
    ml_model: Any,
    val_sample_df: pd.DataFrame,
    background_df: pd.DataFrame,
    n_bg: int = 15,
    base_vectors: list[dict[str, float]] | None = None,
    base_preds: list[float] | None = None,
    base_recon_errs: list[float] | None = None,
) -> FidelityReport:
    """Measure additive reconciliation & perturbation-response fidelity on validation rows."""
    if val_sample_df.empty or background_df.empty:
        raise ValueError("Validation sample and background sample must be non-empty.")

    cols = list(FEATURE_COLUMNS)
    if val_sample_df[cols].isna().any().any():
        raise ValueError("Validation sample contains missing values.")

    if base_vectors is None or base_preds is None or base_recon_errs is None:
        base_vectors, _, base_preds, base_recon_errs = compute_ml_shapley_batch(
            ml_model, val_sample_df, background_df, n_bg=n_bg
        )

    # Scale floor guards against division by zero when predictions or deltas are tiny
    y_vals = (
        val_sample_df["cnt"].to_numpy(dtype=float)
        if "cnt" in val_sample_df.columns
        else np.asarray(base_preds, dtype=float)
    )
    scale_floor = max(float(np.std(y_vals)) if len(y_vals) > 1 else 25.0, 25.0)

    rel_recon_errs = [
        re / max(abs(p), 1.0) for re, p in zip(base_recon_errs, base_preds)
    ]

    group_names = list(ML_FEATURE_GROUPS.keys())
    pert_frames: list[pd.DataFrame] = []
    pert_meta: list[tuple[int, str]] = []
    for idx in range(len(val_sample_df)):
        row_df = val_sample_df.iloc[[idx]]
        for g_name in group_names:
            pert_frames.append(_apply_group_diagnostic_perturbation(row_df, g_name))
            pert_meta.append((idx, g_name))

    pert_batch_df = pd.concat(pert_frames, ignore_index=True)
    pert_vectors, _, pert_preds, _ = compute_ml_shapley_batch(
        ml_model, pert_batch_df, background_df, n_bg=n_bg
    )

    group_total_delta_errs: dict[str, list[float]] = {g: [] for g in group_names}
    group_dir_matches: dict[str, list[bool]] = {g: [] for g in group_names}
    all_total_delta_abs_errs: list[float] = []
    all_total_delta_norm_errs: list[float] = []
    single_group_diag_diffs: list[float] = []
    dir_matches: list[bool] = []

    for (idx, g_name), pert_vec, pert_pred in zip(pert_meta, pert_vectors, pert_preds):
        orig_vec = base_vectors[idx]
        orig_pred = base_preds[idx]
        actual_delta = float(pert_pred - orig_pred)

        # Efficiency reconciliation compares prediction delta against the SUM of all group deltas
        total_expl_delta = float(
            sum(float(pert_vec[g]) - float(orig_vec[g]) for g in group_names)
        )
        total_delta_abs_err = abs(actual_delta - total_expl_delta)
        total_delta_norm_err = total_delta_abs_err / max(abs(actual_delta), scale_floor)

        # Single-group delta is tracked separately as diagnostic info (never assumed equal to full pred delta)
        group_expl_delta = float(pert_vec[g_name]) - float(orig_vec[g_name])
        single_group_diag_diffs.append(abs(actual_delta - group_expl_delta))

        group_total_delta_errs[g_name].append(total_delta_norm_err)
        all_total_delta_abs_errs.append(total_delta_abs_err)
        all_total_delta_norm_errs.append(total_delta_norm_err)
        if abs(actual_delta) > 2.0:
            aligned = (actual_delta > 0 and group_expl_delta > 0) or (
                actual_delta < 0 and group_expl_delta < 0
            )
            dir_matches.append(aligned)
            group_dir_matches[g_name].append(aligned)

    test_count = len(pert_meta)

    mean_rel_recon = float(np.mean(rel_recon_errs)) if rel_recon_errs else 0.0
    mean_norm_total_delta = float(np.mean(all_total_delta_norm_errs)) if all_total_delta_norm_errs else 0.0
    combined_eff_err = 0.5 * mean_rel_recon + 0.5 * mean_norm_total_delta
    recon_score = 100.0 * max(0.0, 1.0 - combined_eff_err)

    dir_rate = float(np.mean(dir_matches)) if dir_matches else 1.0
    directional_score = 100.0 * dir_rate

    # 40% additive efficiency (baseline + perturbed total-sum reconciliation) + 60% behavioral directional alignment
    overall_score = float(np.clip(0.40 * recon_score + 0.60 * directional_score, 0.0, 100.0))

    feature_fidelity: dict[str, float] = {}
    for g in group_names:
        g_recon = 100.0 * max(0.0, 1.0 - float(np.mean(group_total_delta_errs[g])))
        g_dir = float(np.mean(group_dir_matches[g])) if group_dir_matches[g] else 1.0
        feature_fidelity[g] = round(
            float(np.clip(0.40 * g_recon + 0.60 * (100.0 * g_dir), 0.0, 100.0)), 2
        )

    return FidelityReport(
        score=round(overall_score, 2),
        perturbation_test_count=test_count,
        mean_prediction_change_error=round(float(np.mean(all_total_delta_abs_errs)), 4),
        mean_reconciliation_error=round(float(np.mean(base_recon_errs)), 5),
        directional_agreement_rate=round(dir_rate, 4),
        feature_fidelity=feature_fidelity,
        mean_single_group_diagnostic_diff=round(float(np.mean(single_group_diag_diffs)), 2),
        methodology=(
            "Scores 40% additive Shapley efficiency (baseline reconciliation plus perturbed prediction delta vs. "
            "sum of all group attribution deltas) and 60% behavioral directional alignment "
            "(directional_agreement_rate directly contributes 60% for perturbations with |delta| > 2.0; "
            "single-group delta magnitudes are tracked separately as diagnostics)."
        ),
    )
