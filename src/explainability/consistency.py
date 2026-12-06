"""Dimension C: Held-out Validation Consistency across comparable cohorts (0-100)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.core import ML_FEATURE_GROUPS, compute_ml_shapley_batch
from src.explainability.stability import cosine_similarity_safe


@dataclass(frozen=True)
class ConsistencyReport:
    """Measured explanation consistency across comparable held-out validation cohorts."""

    score: float | None
    sufficient_evidence: bool
    cohort_count: int
    evaluated_sample_count: int
    cohort_details: list[dict[str, Any]]
    methodology: str


def _assign_time_regime(hr: int) -> str:
    if 0 <= hr <= 5:
        return "Night (00-05)"
    if 6 <= hr <= 10:
        return "Morning Peak (06-10)"
    if 11 <= hr <= 15:
        return "Midday (11-15)"
    if 16 <= hr <= 20:
        return "Evening Peak (16-20)"
    return "Late Evening (21-23)"


def evaluate_validation_consistency(
    ml_model: Any,
    val_sample_df: pd.DataFrame,
    background_df: pd.DataFrame,
    min_cohort_size: int = 3,
    min_cohorts: int = 2,
    n_bg: int = 15,
    base_vectors: list[dict[str, float]] | None = None,
) -> ConsistencyReport:
    """Evaluate attribution consistency within comparable validation hour/day-type cohorts.

    Groups held-out validation examples into comparable behavioral regimes
    `(time_regime, is_weekend)` so naturally distinct hours (e.g., 3 AM vs 8 AM)
    are not falsely penalized as inconsistent, using leave-one-out cohort centroids
    to eliminate self-similarity inflation.
    """
    if min_cohort_size <= 0 or min_cohorts <= 0 or n_bg <= 0:
        raise ValueError("min_cohort_size, min_cohorts, and n_bg must be positive integers.")

    if val_sample_df.empty or (base_vectors is None and background_df.empty):
        return ConsistencyReport(
            score=None,
            sufficient_evidence=False,
            cohort_count=0,
            evaluated_sample_count=0,
            cohort_details=[],
            methodology="Insufficient validation or background records to evaluate consistency.",
        )

    required_cols = {"hr", "is_weekend"}
    missing_cols = sorted(required_cols - set(val_sample_df.columns))
    if missing_cols:
        raise ValueError(f"val_sample_df is missing required columns: {missing_cols}.")

    hr_series = pd.to_numeric(val_sample_df["hr"], errors="coerce")
    if hr_series.isna().any() or ((hr_series % 1) != 0).any():
        raise ValueError("val_sample_df['hr'] must contain valid integer hours in [0, 23].")
    hr_ints = hr_series.astype(int)
    if ((hr_ints < 0) | (hr_ints > 23)).any():
        raise ValueError("val_sample_df['hr'] contains out-of-range hour values outside [0, 23].")

    wknd_series = pd.to_numeric(val_sample_df["is_weekend"], errors="coerce")
    if wknd_series.isna().any() or not wknd_series.isin([0, 1]).all():
        raise ValueError("val_sample_df['is_weekend'] must contain binary 0/1 values.")
    wknd_ints = wknd_series.astype(int)

    group_names = list(ML_FEATURE_GROUPS.keys())
    if base_vectors is None:
        base_vectors, _, _, _ = compute_ml_shapley_batch(
            ml_model, val_sample_df, background_df, n_bg=n_bg
        )
    else:
        if len(base_vectors) != len(val_sample_df):
            raise ValueError(
                f"Length mismatch: base_vectors ({len(base_vectors)}) != val_sample_df ({len(val_sample_df)})."
            )
        for idx, vec in enumerate(base_vectors):
            missing_groups = [g for g in group_names if g not in vec]
            if missing_groups:
                raise ValueError(
                    f"base_vectors[{idx}] is missing required feature groups: {missing_groups}."
                )
            vals = np.asarray([vec[g] for g in group_names], dtype=float)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"base_vectors[{idx}] contains non-finite (NaN/Inf) attribution values.")

    cohort_indices: dict[tuple[str, int], list[int]] = {}
    for idx, (hr_val, wknd_val) in enumerate(zip(hr_ints.tolist(), wknd_ints.tolist())):
        key = (_assign_time_regime(hr_val), wknd_val)
        cohort_indices.setdefault(key, []).append(idx)

    effective_min_size = max(min_cohort_size, 2)
    cohort_details: list[dict[str, Any]] = []
    weighted_sims: list[float] = []
    total_samples_used = 0
    zero_norm_cohorts_skipped = 0

    for (regime, is_wknd), idxs in sorted(cohort_indices.items()):
        if len(idxs) < effective_min_size:
            continue
        mat = np.asarray(
            [[base_vectors[i][g] for g in group_names] for i in idxs],
            dtype=float,
        )
        if np.all(np.linalg.norm(mat, axis=1) <= 1e-12):
            # Zero-attribution cohorts provide no directional explanation evidence and must not score 100.0
            zero_norm_cohorts_skipped += 1
            continue

        cohort_sum = mat.sum(axis=0)
        n = len(idxs)
        sims: list[float] = []
        for r in range(n):
            loo_centroid = (cohort_sum - mat[r]) / float(n - 1)
            if np.linalg.norm(mat[r]) <= 1e-12 or np.linalg.norm(loo_centroid) <= 1e-12:
                sims.append(0.0)
            else:
                sims.append(max(0.0, cosine_similarity_safe(mat[r], loo_centroid)))

        mean_c = float(np.mean(sims))
        cohort_details.append(
            {
                "cohort": f"{regime} · {'Weekend' if is_wknd else 'Weekday'}",
                "n_samples": len(idxs),
                "mean_similarity": round(mean_c, 4),
                "consistency_score": round(mean_c * 100.0, 2),
            }
        )
        weighted_sims.extend(sims)
        total_samples_used += len(idxs)

    if len(cohort_details) < min_cohorts or total_samples_used == 0:
        extra_note = (
            f" ({zero_norm_cohorts_skipped} zero-attribution cohort(s) excluded.)"
            if zero_norm_cohorts_skipped > 0
            else ""
        )
        return ConsistencyReport(
            score=None,
            sufficient_evidence=False,
            cohort_count=len(cohort_details),
            evaluated_sample_count=total_samples_used,
            cohort_details=cohort_details,
            methodology=(
                f"Insufficient comparable validation cohorts (found {len(cohort_details)} informative "
                f"cohorts with >= {effective_min_size} samples; require {min_cohorts}).{extra_note}"
            ),
        )

    overall = float(np.clip(100.0 * float(np.mean(weighted_sims)), 0.0, 100.0))
    extra_note = (
        f" Excluded {zero_norm_cohorts_skipped} zero-attribution cohort(s)."
        if zero_norm_cohorts_skipped > 0
        else ""
    )
    return ConsistencyReport(
        score=round(overall, 2),
        sufficient_evidence=True,
        cohort_count=len(cohort_details),
        evaluated_sample_count=total_samples_used,
        cohort_details=cohort_details,
        methodology=(
            "Groups held-out validation observations into comparable (time_regime, weekday/weekend) "
            "cohorts and measures within-cohort leave-one-out cosine similarity to peer Shapley vectors. "
            f"Measures explanation consistency, not predictive accuracy.{extra_note}"
        ),
    )
