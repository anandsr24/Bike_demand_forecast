"""Explainable AI, uncertainty assessment, and Explanation Reliability Monitor."""

from __future__ import annotations

from src.explainability.consistency import ConsistencyReport, evaluate_validation_consistency
from src.explainability.core import (
    ML_FEATURE_GROUPS,
    FidelityCheckResult,
    assess_uncertainty_and_conditions,
    compute_ml_shapley_contributions,
    explain_daily_demand,
    explain_model_prediction,
    extract_top_peak_hours,
    validate_explanation_fidelity,
)
from src.explainability.fidelity import FidelityReport, evaluate_explanation_fidelity
from src.explainability.perturbation import (
    INTERACTIVE_PERTURBATION_SPECS,
    InteractivePerturbationResult,
    apply_single_feature_perturbation,
    run_interactive_perturbation,
)
from src.explainability.reliability import (
    ReliabilityWeights,
    classify_trust_category,
    compute_explanation_reliability_report,
    select_validation_sample,
)
from src.explainability.stability import (
    StabilityReport,
    cosine_similarity_safe,
    evaluate_explanation_stability,
)

__all__ = [
    "ML_FEATURE_GROUPS",
    "FidelityCheckResult",
    "assess_uncertainty_and_conditions",
    "compute_ml_shapley_contributions",
    "explain_daily_demand",
    "explain_model_prediction",
    "extract_top_peak_hours",
    "validate_explanation_fidelity",
    "FidelityReport",
    "evaluate_explanation_fidelity",
    "StabilityReport",
    "cosine_similarity_safe",
    "evaluate_explanation_stability",
    "ConsistencyReport",
    "evaluate_validation_consistency",
    "INTERACTIVE_PERTURBATION_SPECS",
    "InteractivePerturbationResult",
    "apply_single_feature_perturbation",
    "run_interactive_perturbation",
    "ReliabilityWeights",
    "classify_trust_category",
    "compute_explanation_reliability_report",
    "select_validation_sample",
]
