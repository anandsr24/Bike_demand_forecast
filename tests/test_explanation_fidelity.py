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


def test_fidelity_reconciles_total_shapley_delta_and_handles_zero_sensitivity(synthetic_ml_bundle) -> None:
    """Verify prediction delta is compared against SUM of all group deltas, and zero-delta models don't divide by zero."""
    _, val_matrix, bg_df = synthetic_ml_bundle

    class _InteractionModel:
        # Nonlinear interaction between lag_168h and origin_last_24h_mean redistributes Shapley across groups
        def predict_matrix(self, df):
            return 0.01 * df["lag_168h"].to_numpy(dtype=float) * df["origin_last_24h_mean"].to_numpy(dtype=float)

    rep_inter = evaluate_explanation_fidelity(_InteractionModel(), val_matrix.iloc[:4], bg_df, n_bg=6)
    # Sum of ALL group deltas must reconcile almost exactly with actual prediction delta (< 0.1)
    assert rep_inter.mean_prediction_change_error < 0.1
    assert rep_inter.mean_single_group_diagnostic_diff >= rep_inter.mean_prediction_change_error
    assert all(0.0 <= v <= 100.0 for v in rep_inter.feature_fidelity.values())

    class _ConstantZeroDeltaModel:
        def predict_matrix(self, df):
            return np.full(len(df), 120.0, dtype=float)

    rep_const = evaluate_explanation_fidelity(_ConstantZeroDeltaModel(), val_matrix.iloc[:3], bg_df, n_bg=4)
    assert np.isfinite(rep_const.score)
    assert rep_const.mean_prediction_change_error == 0.0
    assert rep_const.score == 100.0
