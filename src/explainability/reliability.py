"""Composite Explanation Trust Score and Feature-Level Reliability Monitor."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, get_logger
from src.explainability.consistency import ConsistencyReport, evaluate_validation_consistency
from src.explainability.core import ML_FEATURE_GROUPS, compute_ml_shapley_batch
from src.explainability.fidelity import FidelityReport, evaluate_explanation_fidelity
from src.explainability.stability import StabilityReport, evaluate_explanation_stability
from src.feature_engineering import FEATURE_COLUMNS

logger = get_logger("bikeshare_ai.reliability")


@dataclass(frozen=True)
class ReliabilityWeights:
    """Configurable weights for the Composite Explanation Trust Score."""

    fidelity: float = 0.40
    stability: float = 0.35
    consistency: float = 0.25

    def __post_init__(self) -> None:
        total = self.fidelity + self.stability + self.consistency
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Reliability weights must sum to 1.0, got {total}.")
        if min(self.fidelity, self.stability, self.consistency) < 0.0:
            raise ValueError("Reliability weights must be non-negative.")


def classify_trust_category(score: float | None) -> str:
    """Map numeric 0-100 Explanation Trust Score to an operational display category."""
    if score is None or not np.isfinite(score):
        return "Insufficient evidence"
    if score >= 85.0:
        return "High explanation reliability"
    if score >= 70.0:
        return "Good explanation reliability"
    if score >= 50.0:
        return "Moderate explanation reliability"
    return "Low explanation reliability"


def select_validation_sample(
    val_matrix: pd.DataFrame,
    sample_size: int = 32,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Deterministically select a stratified validation sample across hour regimes & day types."""
    if val_matrix.empty:
        return val_matrix.copy()
    if len(val_matrix) <= sample_size:
        return val_matrix.reset_index(drop=True).copy()

    df = val_matrix.copy()
    df["_regime"] = df["hr"].map(
        lambda h: (
            "night"
            if h <= 5
            else ("morning" if h <= 10 else ("midday" if h <= 15 else ("evening" if h <= 20 else "late")))
        )
    )
    rng = np.random.default_rng(random_seed)
    strata = list(df.groupby(["_regime", "is_weekend"], sort=True))
    n_strata = len(strata)
    per_stratum = max(3, sample_size // max(n_strata, 1))

    # Fill complete strata (>=3 samples each) up to sample_size so cohort consistency always has >=3 samples
    picked_indices: list[int] = []
    for _, grp in strata:
        if len(picked_indices) >= sample_size:
            break
        remaining_budget = sample_size - len(picked_indices)
        take = min(len(grp), per_stratum, remaining_budget)
        if take < min(3, remaining_budget) and len(picked_indices) > 0:
            continue
        chosen = rng.choice(grp.index.to_numpy(), size=take, replace=False)
        picked_indices.extend(chosen.tolist())

    if len(picked_indices) < sample_size:
        remaining = np.setdiff1d(df.index.to_numpy(), np.asarray(picked_indices))
        need = min(len(remaining), sample_size - len(picked_indices))
        if need > 0:
            picked_indices.extend(rng.choice(remaining, size=need, replace=False).tolist())

    sampled = df.loc[sorted(picked_indices)].drop(columns=["_regime"]).reset_index(drop=True)
    return sampled


def _build_feature_reliability_table(
    base_vectors: list[dict[str, float]],
    fidelity_report: FidelityReport,
    stability_report: StabilityReport,
) -> pd.DataFrame:
    """Build feature-level reliability table without penalizing small-magnitude features."""
    rows: list[dict[str, Any]] = []
    for g_name in ML_FEATURE_GROUPS.keys():
        mean_abs_contrib = float(np.mean([abs(v[g_name]) for v in base_vectors]))
        mean_signed_contrib = float(np.mean([v[g_name] for v in base_vectors]))
        fid = float(fidelity_report.feature_fidelity[g_name])
        stab = float(stability_report.feature_stability[g_name])
        combined = 0.55 * fid + 0.45 * stab

        if combined >= 92.0 and stab >= 90.0:
            rel_label = "Reliable"
            reason = "High perturbation stability and consistent attribution response."
        elif combined >= 82.0 and stab >= 80.0:
            rel_label = "Moderate (Sensitive)"
            reason = "Faithful overall, with measurable sensitivity to small demand fluctuations or interactions."
        else:
            rel_label = "Sensitive / Unstable"
            reason = (
                "Contributions shift noticeably under small input perturbations or tree-split interactions."
            )

        rows.append(
            {
                "Feature": g_name,
                "Contribution": round(mean_signed_contrib, 2),
                "Mean |Contribution|": round(mean_abs_contrib, 2),
                "Fidelity": round(fid, 1),
                "Stability": round(stab, 1),
                "Reliability": rel_label,
                "Assessment Note": reason,
            }
        )

    return pd.DataFrame(rows).sort_values("Mean |Contribution|", ascending=False).reset_index(drop=True)


def compute_explanation_reliability_report(
    model_key: str,
    model_obj: Any,
    val_matrix: pd.DataFrame,
    background_df: pd.DataFrame,
    sample_size: int = 32,
    n_bg: int = 15,
    weights: ReliabilityWeights | None = None,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compute the full 3-dimension Explanation Reliability Monitor report on validation data.

    Strictly uses validation samples (`2012-11-06` to `2012-12-03`) and never touches
    final 28-day test records. Returns 'Insufficient evidence' cleanly if the model
    is non-tabular or validation evidence is inadequate.
    """
    t0 = time.perf_counter()
    w = weights if weights is not None else ReliabilityWeights()

    if model_key not in ("ml_hgb", "ml_rf"):
        return {
            "status": "Insufficient evidence",
            "sufficient_evidence": False,
            "reason": (
                f"Model '{model_key}' does not use tabular feature attributions across ML_FEATURE_GROUPS, "
                "so feature-level Shapley fidelity, perturbation stability, and cohort consistency cannot be scored."
            ),
            "trust_score": None,
            "trust_category": "Insufficient evidence",
            "fidelity_score": None,
            "stability_score": None,
            "consistency_score": None,
            "sample_size": 0,
            "perturbation_tests": 0,
            "weights": {"fidelity": w.fidelity, "stability": w.stability, "consistency": w.consistency},
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    if val_matrix is None or len(val_matrix) < 12 or background_df is None or background_df.empty:
        return {
            "status": "Insufficient evidence",
            "sufficient_evidence": False,
            "reason": "Not enough held-out validation samples or background rows to evaluate reliability.",
            "trust_score": None,
            "trust_category": "Insufficient evidence",
            "fidelity_score": None,
            "stability_score": None,
            "consistency_score": None,
            "sample_size": len(val_matrix) if val_matrix is not None else 0,
            "perturbation_tests": 0,
            "weights": {"fidelity": w.fidelity, "stability": w.stability, "consistency": w.consistency},
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    val_sample = select_validation_sample(val_matrix, sample_size=sample_size, random_seed=random_seed)

    # Precompute baseline Shapley vectors ONCE for all 3 dimensions (batched)
    base_vectors, _, base_preds, base_recon_errs = compute_ml_shapley_batch(
        model_obj, val_sample[list(FEATURE_COLUMNS)], background_df, n_bg=n_bg
    )

    fidelity_rep: FidelityReport = evaluate_explanation_fidelity(
        model_obj,
        val_sample,
        background_df,
        n_bg=n_bg,
        base_vectors=base_vectors,
        base_preds=base_preds,
        base_recon_errs=base_recon_errs,
    )
    stability_rep: StabilityReport = evaluate_explanation_stability(
        model_obj,
        val_sample,
        background_df,
        n_trials=3,
        noise_rel_std=0.03,
        n_bg=n_bg,
        random_seed=random_seed,
        base_vectors=base_vectors,
    )
    consistency_rep: ConsistencyReport = evaluate_validation_consistency(
        model_obj,
        val_sample,
        background_df,
        min_cohort_size=3,
        min_cohorts=2,
        n_bg=n_bg,
        base_vectors=base_vectors,
    )

    if not consistency_rep.sufficient_evidence or consistency_rep.score is None:
        return {
            "status": "Insufficient evidence",
            "sufficient_evidence": False,
            "reason": consistency_rep.methodology,
            "trust_score": None,
            "trust_category": "Insufficient evidence",
            "fidelity_score": fidelity_rep.score,
            "stability_score": stability_rep.score,
            "consistency_score": None,
            "sample_size": len(val_sample),
            "perturbation_tests": fidelity_rep.perturbation_test_count + stability_rep.total_perturbation_count,
            "weights": {"fidelity": w.fidelity, "stability": w.stability, "consistency": w.consistency},
            "runtime_sec": round(time.perf_counter() - t0, 3),
        }

    trust_score = round(
        float(
            np.clip(
                w.fidelity * fidelity_rep.score
                + w.stability * stability_rep.score
                + w.consistency * consistency_rep.score,
                0.0,
                100.0,
            )
        ),
        2,
    )
    trust_category = classify_trust_category(trust_score)
    feature_table = _build_feature_reliability_table(base_vectors, fidelity_rep, stability_rep)

    elapsed = round(time.perf_counter() - t0, 3)
    logger.info(
        "Explanation Reliability (%s): Trust=%.2f | Fid=%.2f | Stab=%.2f | Cons=%.2f (%.2fs)",
        model_key,
        trust_score,
        fidelity_rep.score,
        stability_rep.score,
        consistency_rep.score,
        elapsed,
    )

    return {
        "status": "Ready",
        "sufficient_evidence": True,
        "model_key": model_key,
        "trust_score": trust_score,
        "trust_category": trust_category,
        "fidelity_score": fidelity_rep.score,
        "stability_score": stability_rep.score,
        "consistency_score": consistency_rep.score,
        "fidelity_report": fidelity_rep,
        "stability_report": stability_rep,
        "consistency_report": consistency_rep,
        "feature_reliability_df": feature_table,
        "sample_size": len(val_sample),
        "perturbation_tests": fidelity_rep.perturbation_test_count + stability_rep.total_perturbation_count,
        "weights": {"fidelity": w.fidelity, "stability": w.stability, "consistency": w.consistency},
        "runtime_sec": elapsed,
    }
