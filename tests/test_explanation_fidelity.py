"""Tests for Dimension A: Explanation Fidelity calculation and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from src.explainability.fidelity import evaluate_explanation_fidelity


def test_fidelity_score_bounds_and_metrics(synthetic_ml_bundle) -> None:
    model, val_matrix, bg_df = synthetic_ml_bundle
    sample_df = val_matrix.iloc[:8].copy()

    rep = evaluate_explanation_fidelity(model, sample_df, bg_df, n_bg=8)
    assert 0.0 <= rep.score <= 100.0
    assert rep.perturbation_test_count == len(sample_df) * 8
    assert rep.mean_prediction_change_error >= 0.0
    assert rep.mean_reconciliation_error >= 0.0
    assert 0.0 <= rep.directional_agreement_rate <= 1.0
    assert len(rep.feature_fidelity) == 8
    assert all(0.0 <= v <= 100.0 for v in rep.feature_fidelity.values())


def test_fidelity_handles_missing_values_safely(synthetic_ml_bundle) -> None:
    model, _, bg_df = synthetic_ml_bundle
    bad_df = bg_df.iloc[:4].copy()
    bad_df.loc[bad_df.index[0], "lag_168h"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        evaluate_explanation_fidelity(model, bad_df, bg_df, n_bg=5)
