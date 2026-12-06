"""Dimension B: Explanation Stability evaluation under realistic small perturbations (0-100)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED
from src.explainability.core import ML_FEATURE_GROUPS, compute_ml_shapley_batch
from src.feature_engineering import FEATURE_COLUMNS

CONTINUOUS_DEMAND_FEATURES: tuple[str, ...] = (
    "lag_24h",
    "lag_48h",
    "lag_168h",
    "lag_336h",
    "same_hour_7d_mean",
    "same_hour_28d_mean",
    "same_hour_daytype_28d_mean",
    "same_hour_daytype_28d_std",
    "origin_last_24h_mean",
    "origin_last_24h_std",
    "origin_last_168h_mean",
    "origin_last_3h_mean",
)


@dataclass(frozen=True)
class StabilityReport:
    """Measured explanation stability under realistic bounded input perturbations."""

    score: float
    mean_cosine_similarity: float
    perturbation_trials_per_sample: int
    total_perturbation_count: int
    feature_stability: dict[str, float]
    methodology: str


def cosine_similarity_safe(u: np.ndarray, v: np.ndarray) -> float:
    """Compute cosine similarity with safe zero-vector and finite handling."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if u_arr.shape != v_arr.shape or u_arr.size == 0:
        raise ValueError("Vectors must have matching non-empty shape for cosine similarity.")
    if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr))):
        raise ValueError("Cosine similarity inputs must be finite.")

    norm_u = float(np.linalg.norm(u_arr))
    norm_v = float(np.linalg.norm(v_arr))
    if norm_u <= 1e-12 and norm_v <= 1e-12:
        return 1.0
    if norm_u <= 1e-12 or norm_v <= 1e-12:
        return 0.0
    sim = float(np.dot(u_arr, v_arr) / (norm_u * norm_v))
    return float(np.clip(sim, -1.0, 1.0))


def evaluate_explanation_stability(
    ml_model: Any,
    val_sample_df: pd.DataFrame,
    background_df: pd.DataFrame,
    n_trials: int = 3,
    noise_rel_std: float = 0.03,
    n_bg: int = 15,
    random_seed: int = RANDOM_SEED,
    base_vectors: list[dict[str, float]] | None = None,
) -> StabilityReport:
    """Measure explanation vector consistency under small bounded realistic perturbations."""
    if val_sample_df.empty or background_df.empty:
        raise ValueError("Validation sample and background sample must be non-empty.")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    cols = list(FEATURE_COLUMNS)
    if val_sample_df[cols].isna().any().any():
        raise ValueError("Validation sample contains missing values.")

    group_names = list(ML_FEATURE_GROUPS.keys())
    if base_vectors is None:
        base_vectors, _, _, _ = compute_ml_shapley_batch(
            ml_model, val_sample_df, background_df, n_bg=n_bg
        )

    # Realistic bounds from background/validation history to avoid impossible feature values
    feat_bounds: dict[str, tuple[float, float]] = {}
    for col in CONTINUOUS_DEMAND_FEATURES:
        col_min = max(0.0, float(min(background_df[col].min(), val_sample_df[col].min())))
        col_max = max(col_min + 1.0, float(max(background_df[col].max(), val_sample_df[col].max())))
        feat_bounds[col] = (col_min, col_max)

    rng = np.random.default_rng(random_seed)
    pert_frames: list[pd.DataFrame] = []
    pert_sample_indices: list[int] = []

    for idx in range(len(val_sample_df)):
        row_df = val_sample_df.iloc[[idx]]
        for _ in range(n_trials):
            pert = row_df.copy()
            for col in CONTINUOUS_DEMAND_FEATURES:
                val = float(pert[col].iloc[0])
                jitter = float(rng.normal(0.0, noise_rel_std * max(val, 5.0)))
                lo, hi = feat_bounds[col]
                pert[col] = float(np.clip(val + jitter, lo, hi))
            pert_frames.append(pert)
            pert_sample_indices.append(idx)

    pert_batch_df = pd.concat(pert_frames, ignore_index=True)
    pert_vectors, _, _, _ = compute_ml_shapley_batch(
        ml_model, pert_batch_df, background_df, n_bg=n_bg
    )

    cos_sims: list[float] = []
    group_abs_diffs: dict[str, list[float]] = {g: [] for g in group_names}
    for idx, pert_map in zip(pert_sample_indices, pert_vectors):
        u = np.asarray([base_vectors[idx][g] for g in group_names], dtype=float)
        v = np.asarray([pert_map[g] for g in group_names], dtype=float)
        cos_sims.append(cosine_similarity_safe(u, v))
        for g_idx, g_name in enumerate(group_names):
            group_abs_diffs[g_name].append(abs(float(v[g_idx] - u[g_idx])))

    mean_sim = float(np.mean(cos_sims)) if cos_sims else 0.0
    score = float(np.clip(100.0 * max(0.0, mean_sim), 0.0, 100.0))

    # Per-feature stability normalized by each group's dispersion across validation samples
    feature_stability: dict[str, float] = {}
    for g_name in group_names:
        g_vals = np.asarray([bv[g_name] for bv in base_vectors], dtype=float)
        g_scale = max(float(np.std(g_vals)) if len(g_vals) > 1 else 10.0, 10.0)
        mean_shift = float(np.mean(group_abs_diffs[g_name])) if group_abs_diffs[g_name] else 0.0
        stab = 100.0 * max(0.0, 1.0 - (mean_shift / g_scale))
        feature_stability[g_name] = round(float(np.clip(stab, 0.0, 100.0)), 2)

    return StabilityReport(
        score=round(score, 2),
        mean_cosine_similarity=round(mean_sim, 4),
        perturbation_trials_per_sample=n_trials,
        total_perturbation_count=len(cos_sims),
        feature_stability=feature_stability,
        methodology=(
            f"Applies {n_trials} realistic +/-{noise_rel_std*100:.0f}% bounded continuous-demand "
            "perturbations per validation sample (preserving valid calendar & cyclical invariants) "
            "and measures mean cosine similarity between original and perturbed Shapley vectors."
        ),
    )
