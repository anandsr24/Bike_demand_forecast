"""Tests for Dimension B: Explanation Stability, cosine similarity, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from src.explainability.stability import (
    cosine_similarity_safe,
    evaluate_explanation_stability,
)


def test_cosine_similarity_zero_vector_and_invalid_inputs() -> None:
    z = np.zeros(8)
    v = np.array([1.0, -2.0, 0.5, 0.0, 3.0, -1.0, 0.2, 0.1])
    assert cosine_similarity_safe(z, z) == 1.0
    assert cosine_similarity_safe(z, v) == 0.0
    assert cosine_similarity_safe(v, v) == pytest.approx(1.0)
    assert cosine_similarity_safe(v, -v) == pytest.approx(-1.0)

    with pytest.raises(ValueError):
        cosine_similarity_safe(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_stability_score_reproducibility_and_bounds(synthetic_ml_bundle) -> None:
    model, _, bg_df = synthetic_ml_bundle
    sample_df = bg_df.iloc[:6].copy()

    r1 = evaluate_explanation_stability(model, sample_df, bg_df, n_trials=2, n_bg=8, random_seed=42)
    r2 = evaluate_explanation_stability(model, sample_df, bg_df, n_trials=2, n_bg=8, random_seed=42)

    assert r1.score == r2.score
    assert r1.mean_cosine_similarity == r2.mean_cosine_similarity
    assert 0.0 <= r1.score <= 100.0
    assert r1.total_perturbation_count == 12
    assert all(0.0 <= val <= 100.0 for val in r1.feature_stability.values())


def test_stability_rejects_missing_values(synthetic_ml_bundle) -> None:
    model, _, bg_df = synthetic_ml_bundle
    bad = bg_df.iloc[:4].copy()
    bad.loc[bad.index[1], "origin_last_24h_mean"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        evaluate_explanation_stability(model, bad, bg_df, n_trials=2, n_bg=5)
