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

    group_norm_errs: dict[str, list[float]] = {g: [] for g in group_names}
    all_raw_errs: list[float] = []
    all_norm_errs: list[float] = []
    dir_matches: list[bool] = []

    for (idx, g_name), pert_vec, pert_pred in zip(pert_meta, pert_vectors, pert_preds):
        orig_vec = base_vectors[idx]
        orig_pred = base_preds[idx]
        actual_delta = pert_pred - orig_pred
        expl_delta = pert_vec[g_name] - orig_vec[g_name]
        abs_err = abs(actual_delta - expl_delta)
        norm_err = abs_err / max(abs(actual_delta), scale_floor)

        group_norm_errs[g_name].append(norm_err)
        all_raw_errs.append(abs_err)
        all_norm_errs.append(norm_err)
        if abs(actual_delta) > 2.0:
            dir_matches.append(
                (actual_delta > 0 and expl_delta > 0) or (actual_delta < 0 and expl_delta < 0)
            )
    test_count = len(pert_meta)

    mean_rel_recon = float(np.mean(rel_recon_errs)) if rel_recon_errs else 0.0
    mean_norm_pert = float(np.mean(all_norm_errs)) if all_norm_errs else 1.0
    recon_score = 100.0 * max(0.0, 1.0 - mean_rel_recon)
    pert_score = 100.0 * max(0.0, 1.0 - mean_norm_pert)
    overall_score = float(np.clip(0.40 * recon_score + 0.60 * pert_score, 0.0, 100.0))

    feature_fidelity = {
        g: round(float(np.clip(100.0 * max(0.0, 1.0 - np.mean(errs)), 0.0, 100.0)), 2)
        for g, errs in group_norm_errs.items()
    }

    return FidelityReport(
        score=round(overall_score, 2),
        perturbation_test_count=test_count,
        mean_prediction_change_error=round(float(np.mean(all_raw_errs)), 2),
        mean_reconciliation_error=round(float(np.mean(base_recon_errs)), 5),
        directional_agreement_rate=round(float(np.mean(dir_matches)) if dir_matches else 1.0, 4),
        feature_fidelity=feature_fidelity,
        methodology=(
            "Combines additive Shapley efficiency reconciliation (Prediction vs Baseline + Sum) "
            "with single-group diagnostic perturbations comparing model prediction delta against the "
            "perturbed group's contribution shift (capturing interaction spillover)."
        ),
    )
