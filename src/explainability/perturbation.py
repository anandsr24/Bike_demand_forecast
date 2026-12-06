"""Interactive explanation perturbation engine (temporary copies only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.core import ML_FEATURE_GROUPS, compute_ml_shapley_contributions
from src.explainability.stability import cosine_similarity_safe
from src.feature_engineering import FEATURE_COLUMNS

# Realistic allowed ranges & types for interactive user perturbation
INTERACTIVE_PERTURBATION_SPECS: dict[str, dict[str, Any]] = {
    "lag_168h": {
        "label": "Previous Week Same Hour (lag_168h)",
        "group": "Previous Week Demand (7d & 14d ago)",
        "kind": "numeric",
        "min_val": 0.0,
        "max_val": 1000.0,
        "step": 5.0,
    },
    "lag_24h": {
        "label": "Yesterday Same Hour (lag_24h)",
        "group": "Recent 1-2 Day Demand (24h & 48h ago)",
        "kind": "numeric",
        "min_val": 0.0,
        "max_val": 1000.0,
        "step": 5.0,
    },
    "same_hour_daytype_28d_mean": {
        "label": "28-Day Same-Hour & Day-Type Avg",
        "group": "Historical Same-Hour Pattern",
        "kind": "numeric",
        "min_val": 0.0,
        "max_val": 1000.0,
        "step": 5.0,
    },
    "origin_last_24h_mean": {
        "label": "Prior 24h Overall Mean Demand",
        "group": "Recent Overall Demand Level",
        "kind": "numeric",
        "min_val": 0.0,
        "max_val": 600.0,
        "step": 5.0,
    },
    "origin_last_3h_mean": {
        "label": "Late-Evening Pre-Origin Mean (last 3h)",
        "group": "Recent Overall Demand Level",
        "kind": "numeric",
        "min_val": 0.0,
        "max_val": 600.0,
        "step": 5.0,
    },
    "holiday": {
        "label": "Public Holiday Status (categorical)",
        "group": "Public Holiday Status",
        "kind": "categorical",
        "options": {0: "Ordinary Day (0)", 1: "Public Holiday (1)"},
    },
    "is_weekend": {
        "label": "Day Type: Weekday vs Weekend (categorical)",
        "group": "Day Type (Weekday vs Weekend)",
        "kind": "categorical",
        "options": {0: "Weekday (0)", 1: "Weekend (1)"},
    },
    "mnth": {
        "label": "Calendar Month (categorical)",
        "group": "Month / Seasonality",
        "kind": "categorical",
        "options": {
            1: "Jan (1)", 2: "Feb (2)", 3: "Mar (3)", 4: "Apr (4)",
            5: "May (5)", 6: "Jun (6)", 7: "Jul (7)", 8: "Aug (8)",
            9: "Sep (9)", 10: "Oct (10)", 11: "Nov (11)", 12: "Dec (12)",
        },
    },
}


@dataclass
class InteractivePerturbationResult:
    """Comparison between original and perturbed predictions and Shapley explanations."""

    feature_name: str
    feature_label: str
    feature_group: str
    original_value: float | int
    perturbed_value: float | int
    original_prediction: float
    perturbed_prediction: float
    prediction_delta: float
    original_group_contribution: float
    perturbed_group_contribution: float
    contribution_delta: float
    explanation_cosine_similarity: float
    comparison_df: pd.DataFrame
    assessment: str


def apply_single_feature_perturbation(
    feature_row: pd.DataFrame,
    feature_name: str,
    new_value: float | int,
) -> pd.DataFrame:
    """Return a physically valid temporary copy with `feature_name` set to `new_value`."""
    if feature_name not in INTERACTIVE_PERTURBATION_SPECS:
        raise ValueError(f"Unsupported perturbation feature: '{feature_name}'.")
    if feature_row.empty:
        raise ValueError("feature_row cannot be empty.")

    spec = INTERACTIVE_PERTURBATION_SPECS[feature_name]
    pert = feature_row.iloc[[0]].copy()

    if spec["kind"] == "numeric":
        val = float(new_value)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite value provided for '{feature_name}'.")
        if val < spec["min_val"] or val > spec["max_val"]:
            raise ValueError(
                f"Value {val} for '{feature_name}' is outside allowed range "
                f"[{spec['min_val']}, {spec['max_val']}]."
            )
        pert[feature_name] = val
    else:
        cat_val = int(new_value)
        if cat_val not in spec["options"]:
            raise ValueError(
                f"Invalid category '{cat_val}' for '{feature_name}'. "
                f"Allowed: {list(spec['options'].keys())}."
            )
        if feature_name == "holiday":
            pert["holiday"] = cat_val
            pert["workingday"] = 1 if (int(pert["is_weekend"].iloc[0]) == 0 and cat_val == 0) else 0
        elif feature_name == "is_weekend":
            pert["is_weekend"] = cat_val
            new_dow = 5 if cat_val == 1 else 2  # Saturday vs Wednesday
            pert["dow"] = new_dow
            pert["dow_sin"] = np.sin(2.0 * np.pi * new_dow / 7.0)
            pert["dow_cos"] = np.cos(2.0 * np.pi * new_dow / 7.0)
            pert["workingday"] = 1 if (cat_val == 0 and int(pert["holiday"].iloc[0]) == 0) else 0
        elif feature_name == "mnth":
            pert["mnth"] = cat_val
            pert["mnth_sin"] = np.sin(2.0 * np.pi * (cat_val - 1) / 12.0)
            pert["mnth_cos"] = np.cos(2.0 * np.pi * (cat_val - 1) / 12.0)

    return pert


def run_interactive_perturbation(
    ml_model: Any,
    feature_row: pd.DataFrame,
    background_df: pd.DataFrame,
    feature_name: str,
    new_value: float | int,
    n_bg: int = 25,
) -> InteractivePerturbationResult:
    """Recalculate prediction and exact Shapley contributions on a temporary perturbed copy."""
    if feature_name not in INTERACTIVE_PERTURBATION_SPECS:
        raise ValueError(f"Unsupported perturbation feature: '{feature_name}'.")
    if feature_row.empty:
        raise ValueError("feature_row cannot be empty.")
    missing_cols = [c for c in FEATURE_COLUMNS if c not in feature_row.columns]
    if missing_cols:
        raise ValueError(f"feature_row is missing required columns: {missing_cols}.")

    spec = INTERACTIVE_PERTURBATION_SPECS[feature_name]
    group_name = spec["group"]
    orig_val = (
        int(feature_row[feature_name].iloc[0])
        if spec["kind"] == "categorical"
        else round(float(feature_row[feature_name].iloc[0]), 2)
    )

    pert_row = apply_single_feature_perturbation(feature_row, feature_name, new_value)
    pert_val = (
        int(pert_row[feature_name].iloc[0])
        if spec["kind"] == "categorical"
        else round(float(pert_row[feature_name].iloc[0]), 2)
    )

    orig_df, _, orig_pred, _ = compute_ml_shapley_contributions(
        ml_model, feature_row[list(FEATURE_COLUMNS)].iloc[[0]], background_df, n_bg=n_bg
    )
    pert_df, _, pert_pred, _ = compute_ml_shapley_contributions(
        ml_model, pert_row[list(FEATURE_COLUMNS)].iloc[[0]], background_df, n_bg=n_bg
    )

    orig_map = dict(zip(orig_df["factor"], orig_df["contribution"]))
    pert_map = dict(zip(pert_df["factor"], pert_df["contribution"]))
    group_names = list(ML_FEATURE_GROUPS.keys())

    u = np.asarray([orig_map[g] for g in group_names], dtype=float)
    v = np.asarray([pert_map[g] for g in group_names], dtype=float)
    cos_sim = cosine_similarity_safe(u, v)

    comp_rows = [
        {
            "Feature Group": g,
            "Original Contribution": round(float(orig_map[g]), 2),
            "Perturbed Contribution": round(float(pert_map[g]), 2),
            "Contribution Change": round(float(pert_map[g] - orig_map[g]), 2),
        }
        for g in group_names
    ]
    comp_df = pd.DataFrame(comp_rows).sort_values(
        "Contribution Change", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    pred_delta = float(pert_pred - orig_pred)
    orig_gc = float(orig_map[group_name])
    pert_gc = float(pert_map[group_name])
    contrib_delta = pert_gc - orig_gc

    if abs(pred_delta) < 1.0:
        assessment = (
            f"Minimal prediction sensitivity: changing this input altered the forecast by "
            f"{pred_delta:+.2f} bikes (< 1 bike); actual explanation cosine similarity is {cos_sim:.3f}."
        )
    elif (pred_delta > 0 and contrib_delta > 0) or (pred_delta < 0 and contrib_delta < 0):
        assessment = (
            f"Directionally faithful response: prediction shifted {pred_delta:+.1f} bikes and "
            f"'{group_name}' contribution moved consistently by {contrib_delta:+.1f} bikes "
            f"(vector cosine similarity: {cos_sim:.3f})."
        )
    else:
        assessment = (
            f"Interaction sensitivity detected: prediction shifted {pred_delta:+.1f} bikes while "
            f"'{group_name}' attribution moved {contrib_delta:+.1f} bikes due to cross-feature tree splits "
            f"(cosine similarity: {cos_sim:.3f})."
        )

    return InteractivePerturbationResult(
        feature_name=feature_name,
        feature_label=spec["label"],
        feature_group=group_name,
        original_value=orig_val,
        perturbed_value=pert_val,
        original_prediction=round(orig_pred, 2),
        perturbed_prediction=round(pert_pred, 2),
        prediction_delta=round(pred_delta, 2),
        original_group_contribution=round(orig_gc, 2),
        perturbed_group_contribution=round(pert_gc, 2),
        contribution_delta=round(contrib_delta, 2),
        explanation_cosine_similarity=round(cos_sim, 4),
        comparison_df=comp_df,
        assessment=assessment,
    )
