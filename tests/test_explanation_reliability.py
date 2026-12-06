"""Tests for Validation Consistency, Composite Trust Score, leakage guard, and UI fallback."""

from __future__ import annotations

import hashlib
import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import DATA_PATH, MODELS_DIR
from src.data_preprocessing import (
    extract_observed_holidays,
    get_chronological_splits,
    load_raw_data,
    preprocess_hourly_data,
)
from src.explainability.consistency import evaluate_validation_consistency
from src.explainability.core import ML_FEATURE_GROUPS
from src.explainability.reliability import (
    ReliabilityWeights,
    classify_trust_category,
    compute_explanation_reliability_report,
)
from src.feature_engineering import build_feature_matrix_over_dates


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_composite_weights_and_category_normalization() -> None:
    w = ReliabilityWeights(fidelity=0.40, stability=0.35, consistency=0.25)
    assert w.fidelity + w.stability + w.consistency == pytest.approx(1.0)

    with pytest.raises(ValueError):
        ReliabilityWeights(fidelity=0.5, stability=0.5, consistency=0.5)

    assert classify_trust_category(90.0) == "High explanation reliability"
    assert classify_trust_category(75.0) == "Good explanation reliability"
    assert classify_trust_category(55.0) == "Moderate explanation reliability"
    assert classify_trust_category(30.0) == "Low explanation reliability"
    assert classify_trust_category(None) == "Insufficient evidence"


@pytest.mark.integration
def test_validation_consistency_and_reliability_monitor_no_test_leakage(
    require_model_artifacts,
) -> None:
    raw = load_raw_data()
    hourly = preprocess_hourly_data(raw)
    holidays = extract_observed_holidays(raw)
    splits = get_chronological_splits(hourly)

    # Hash raw data and model artifact before & after to guarantee zero mutation
    data_hash_before = _sha256(DATA_PATH)
    model_path = MODELS_DIR / "ml_forecaster.joblib"
    model_hash_before = _sha256(model_path)

    # Poison ALL test dates (>= test_start_date) to prove reliability monitor never touches test data
    poisoned_hourly = hourly.copy()
    poisoned_hourly.loc[poisoned_hourly["date"] >= splits.test_start_date, "cnt"] = 999999.0

    pre_test = poisoned_hourly.loc[poisoned_hourly["date"] <= splits.val_end_date].copy()
    val_matrix = build_feature_matrix_over_dates(
        pre_test, splits.val_dates[:8], holiday_dates=holidays, observed_only=True
    )

    model = joblib.load(model_path)
    bg_df = pd.read_csv(MODELS_DIR / "ml_background_sample.csv")

    cons = evaluate_validation_consistency(model, val_matrix.iloc[:16], bg_df, n_bg=8)
    assert cons.sufficient_evidence
    assert cons.score is not None and 0.0 <= cons.score <= 100.0

    rep = compute_explanation_reliability_report(
        model_key="ml_hgb",
        model_obj=model,
        val_matrix=val_matrix,
        background_df=bg_df,
        sample_size=16,
        n_bg=8,
    )
    assert rep["sufficient_evidence"] is True
    assert 0.0 <= rep["trust_score"] <= 100.0
    expected_composite = round(
        0.40 * rep["fidelity_score"]
        + 0.35 * rep["stability_score"]
        + 0.25 * rep["consistency_score"],
        2,
    )
    assert rep["trust_score"] == pytest.approx(expected_composite, abs=0.02)
    assert list(rep["feature_reliability_df"].columns) == [
        "Feature",
        "Contribution",
        "Mean |Contribution|",
        "Fidelity",
        "Stability",
        "Reliability",
        "Assessment Note",
    ]

    assert _sha256(DATA_PATH) == data_hash_before
    assert _sha256(model_path) == model_hash_before


@pytest.mark.integration
def test_insufficient_evidence_handling_backend_and_dashboard(
    require_model_artifacts,
    require_evaluation_outputs,
) -> None:
    naive = joblib.load(MODELS_DIR / "seasonal_naive.joblib")
    bg_df = pd.read_csv(MODELS_DIR / "ml_background_sample.csv")

    rep_naive = compute_explanation_reliability_report(
        model_key="seasonal_naive",
        model_obj=naive,
        val_matrix=bg_df,
        background_df=bg_df,
    )
    assert rep_naive["status"] == "Insufficient evidence"
    assert rep_naive["sufficient_evidence"] is False
    assert rep_naive["trust_score"] is None

    # Insufficient sample size (< 12) for ML model also returns Insufficient evidence
    hgb = joblib.load(MODELS_DIR / "ml_forecaster.joblib")
    rep_small = compute_explanation_reliability_report(
        model_key="ml_hgb",
        model_obj=hgb,
        val_matrix=bg_df.iloc[:4],
        background_df=bg_df,
    )
    assert rep_small["status"] == "Insufficient evidence"
    assert rep_small["trust_score"] is None

    # Verify clean 2-tab Streamlit dashboard handles seasonal_naive cleanly without ML SHAP perturbation
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    assert not at.exception
    at.selectbox[0].select("seasonal_naive").run()
    assert not at.exception
    assert any("apply only when HistGradientBoosting (ML) is selected" in i.value for i in at.info)


def _make_base_vector(values: list[float] | None = None) -> dict[str, float]:
    groups = list(ML_FEATURE_GROUPS.keys())
    if values is None:
        values = [0.0] * len(groups)
    return dict(zip(groups, values))


def test_consistency_validation_and_error_handling() -> None:
    df = pd.DataFrame({"hr": [8, 9, 10, 12, 13, 14], "is_weekend": [0, 0, 0, 1, 1, 1]})
    bg = pd.DataFrame({"dummy": [1.0]})
    valid_vecs = [_make_base_vector([10.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0, 0.0]) for _ in range(6)]

    # Invalid hyperparameters
    with pytest.raises(ValueError, match="positive"):
        evaluate_validation_consistency(None, df, bg, min_cohort_size=0, base_vectors=valid_vecs)
    with pytest.raises(ValueError, match="positive"):
        evaluate_validation_consistency(None, df, bg, min_cohorts=0, base_vectors=valid_vecs)
    with pytest.raises(ValueError, match="positive"):
        evaluate_validation_consistency(None, df, bg, n_bg=-1, base_vectors=valid_vecs)

    # Missing required columns
    with pytest.raises(ValueError, match="missing required columns"):
        evaluate_validation_consistency(None, df.drop(columns=["hr"]), bg, base_vectors=valid_vecs)

    # Out-of-range / non-integer hr
    bad_hr = df.copy()
    bad_hr.loc[0, "hr"] = 24
    with pytest.raises(ValueError, match="out-of-range"):
        evaluate_validation_consistency(None, bad_hr, bg, base_vectors=valid_vecs)

    bad_hr2 = df.copy()
    bad_hr2.loc[0, "hr"] = -1
    with pytest.raises(ValueError, match="out-of-range"):
        evaluate_validation_consistency(None, bad_hr2, bg, base_vectors=valid_vecs)

    # Invalid is_weekend
    bad_wknd = df.copy()
    bad_wknd.loc[0, "is_weekend"] = 2
    with pytest.raises(ValueError, match="binary 0/1"):
        evaluate_validation_consistency(None, bad_wknd, bg, base_vectors=valid_vecs)

    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        evaluate_validation_consistency(None, df, bg, base_vectors=valid_vecs[:4])

    # Missing group key
    incomplete_vecs = list(valid_vecs)
    incomplete_vecs[0] = {k: v for k, v in valid_vecs[0].items() if k != "Time of Day (Hour)"}
    with pytest.raises(ValueError, match="missing required feature groups"):
        evaluate_validation_consistency(None, df, bg, base_vectors=incomplete_vecs)

    # NaN / Inf values rejected
    nan_vecs = list(valid_vecs)
    nan_vecs[1] = _make_base_vector([np.nan, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_validation_consistency(None, df, bg, base_vectors=nan_vecs)

    inf_vecs = list(valid_vecs)
    inf_vecs[2] = _make_base_vector([np.inf, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_validation_consistency(None, df, bg, base_vectors=inf_vecs)


def test_consistency_zero_vector_cohorts_and_leave_one_out_centroid() -> None:
    df = pd.DataFrame({"hr": [8, 9, 17, 18], "is_weekend": [0, 0, 0, 0]})
    bg = pd.DataFrame({"dummy": [1.0]})

    # 1. Pure zero-attribution vectors must NOT score 100.0; must return Insufficient evidence
    zeros = [_make_base_vector() for _ in range(4)]
    rep_zero = evaluate_validation_consistency(
        None, df, bg, min_cohort_size=2, min_cohorts=2, base_vectors=zeros
    )
    assert rep_zero.sufficient_evidence is False
    assert rep_zero.score is None
    assert rep_zero.cohort_count == 0

    # 2. Leave-one-out centroid eliminates self-similarity bias in small cohorts:
    # Cohort A (8, 9): orthogonal vectors -> LOO cosine similarity MUST be 0.0 (not 0.7071)
    # Cohort B (17, 18): opposite vectors -> LOO cosine similarity MUST be 0.0 (clamped)
    vecs_ortho = [
        _make_base_vector([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        _make_base_vector([0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        _make_base_vector([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        _make_base_vector([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    rep_ortho = evaluate_validation_consistency(
        None, df, bg, min_cohort_size=2, min_cohorts=2, base_vectors=vecs_ortho
    )
    assert rep_ortho.sufficient_evidence is True
    assert rep_ortho.score == 0.0

    # 3. Identical non-zero vectors yield 100.0; single cohort < min_cohorts=2 returns Insufficient evidence
    vecs_same = [_make_base_vector([10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) for _ in range(4)]
    rep_same = evaluate_validation_consistency(
        None, df, bg, min_cohort_size=2, min_cohorts=2, base_vectors=vecs_same
    )
    assert rep_same.sufficient_evidence is True
    assert rep_same.score == 100.0

    rep_one_cohort = evaluate_validation_consistency(
        None, df.iloc[:2], bg, min_cohort_size=2, min_cohorts=2, base_vectors=vecs_same[:2]
    )
    assert rep_one_cohort.sufficient_evidence is False
    assert rep_one_cohort.score is None
