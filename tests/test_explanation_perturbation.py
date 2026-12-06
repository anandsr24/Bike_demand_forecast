"""Tests for Interactive Explanation Perturbation Demo and input immutability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.explainability.perturbation import (
    apply_single_feature_perturbation,
    run_interactive_perturbation,
)


def test_interactive_perturbation_recalculates_without_mutating_inputs(synthetic_ml_bundle) -> None:
    model, _, bg_df = synthetic_ml_bundle
    orig_row = bg_df.iloc[[0]].copy()
    orig_snapshot = orig_row.copy(deep=True)

    res = run_interactive_perturbation(
        ml_model=model,
        feature_row=orig_row,
        background_df=bg_df,
        feature_name="lag_168h",
        new_value=float(orig_row["lag_168h"].iloc[0]) + 150.0,
        n_bg=10,
    )

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(orig_row, orig_snapshot)
    assert res.prediction_delta == pytest.approx(res.perturbed_prediction - res.original_prediction, abs=0.05)
    assert -1.0 <= res.explanation_cosine_similarity <= 1.0
    assert len(res.comparison_df) == 8
    assert "stayed high" not in res.assessment or res.explanation_cosine_similarity >= 0.8


def test_categorical_perturbation_keeps_calendar_consistent(synthetic_ml_bundle) -> None:
    _, _, bg_df = synthetic_ml_bundle
    orig_row = bg_df.iloc[[0]].copy()
    orig_row["is_weekend"] = 0
    orig_row["holiday"] = 0
    orig_row["workingday"] = 1

    pert_hol = apply_single_feature_perturbation(orig_row, "holiday", 1)
    assert int(pert_hol["holiday"].iloc[0]) == 1
    assert int(pert_hol["workingday"].iloc[0]) == 0

    pert_wk = apply_single_feature_perturbation(orig_row, "is_weekend", 1)
    assert int(pert_wk["is_weekend"].iloc[0]) == 1
    assert int(pert_wk["workingday"].iloc[0]) == 0
    assert np.isclose(
        float(pert_wk["dow_sin"].iloc[0]) ** 2 + float(pert_wk["dow_cos"].iloc[0]) ** 2,
        1.0,
    )


def test_perturbation_rejects_invalid_ranges_and_unknown_features(synthetic_ml_bundle) -> None:
    model, _, bg_df = synthetic_ml_bundle
    row = bg_df.iloc[[0]].copy()

    with pytest.raises(ValueError, match="outside allowed range"):
        apply_single_feature_perturbation(row, "lag_168h", -10.0)

    with pytest.raises(ValueError, match="outside allowed range"):
        apply_single_feature_perturbation(row, "lag_168h", 5000.0)

    with pytest.raises(ValueError, match="Invalid category"):
        apply_single_feature_perturbation(row, "holiday", 2)

    with pytest.raises(ValueError, match="Unsupported perturbation feature"):
        apply_single_feature_perturbation(row, "temp", 0.5)

    with pytest.raises(ValueError, match="Unsupported perturbation feature"):
        run_interactive_perturbation(model, row, bg_df, "unknown_col", 1.0)

    with pytest.raises(ValueError, match="missing required columns"):
        run_interactive_perturbation(model, row.drop(columns=["lag_168h"]), bg_df, "lag_168h", 50.0)
