"""System-wide operator recommendations derived from 24h aggregate forecasts.

Note: UCI Bike Sharing provides aggregate system-wide rentals only, so all
operational guidance stays strictly at the fleet/system level (never inventing
individual station names or station-level deficits).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.forecasting import ForecastResult


def _find_lowest_demand_window(f_df: Any, window_hours: int = 4) -> tuple[int, int, float]:
    """Find the lowest-demand consecutive `window_hours` block for maintenance."""
    ordered = f_df.sort_values("hr").reset_index(drop=True)
    preds = ordered["predicted_cnt"].to_numpy(dtype=float)
    best_start = 0
    best_sum = float("inf")
    for start in range(0, len(preds) - window_hours + 1):
        block_sum = float(np.sum(preds[start : start + window_hours]))
        if block_sum < best_sum:
            best_sum = block_sum
            best_start = start
    return best_start, (best_start + window_hours - 1) % 24, best_sum


def generate_operator_recommendations(
    forecast_res: ForecastResult,
    daily_summary: dict[str, Any],
    peaks: list[dict[str, Any]],
    uncertainty_info: dict[str, Any],
) -> list[dict[str, str]]:
    """Produce measurable, system-level operational recommendations."""
    f_df = forecast_res.forecast_df
    recs: list[dict[str, str]] = []

    pred_total = daily_summary["predicted_total"]
    pct_change = daily_summary["pct_change"]
    has_warnings = uncertainty_info["has_warnings"]
    is_holiday = bool(int(f_df["holiday"].iloc[0]) == 1)
    is_weekend = bool(int(f_df["is_weekend"].iloc[0]) == 1)

    # 1. Peak readiness recommendation
    peak_hours_str = ", ".join(p["hour_label"] for p in peaks)
    top_peak = peaks[0]
    prep_hr = max(0, int(top_peak["hr"]) - 1)
    recs.append(
        {
            "category": "Peak Fleet Readiness",
            "priority": "High",
            "recommendation": (
                f"Complete fleet staging by {prep_hr:02d}:00 ahead of the top three predicted peaks "
                f"({peak_hours_str}); peak #1 at {top_peak['hour_label']} is projected at "
                f"~{top_peak['predicted_cnt']:.0f} system-wide rentals/hr."
            ),
        }
    )

    # 2. Morning vs Evening / Day-type staffing rhythm
    morning_sum = float(f_df.loc[f_df["hr"].between(7, 9), "predicted_cnt"].sum())
    evening_sum = float(f_df.loc[f_df["hr"].between(16, 19), "predicted_cnt"].sum())
    if not is_weekend and not is_holiday:
        recs.append(
            {
                "category": "Commute Window Staffing",
                "priority": "Medium",
                "recommendation": (
                    f"Expect bimodal commuter demand: ~{morning_sum:,.0f} rentals in 07:00–09:00 "
                    f"and ~{evening_sum:,.0f} rentals in 16:00–19:00. Schedule midday field checks "
                    "between 10:00 and 15:00 before evening rush builds."
                ),
            }
        )
    else:
        midday_sum = float(f_df.loc[f_df["hr"].between(11, 16), "predicted_cnt"].sum())
        day_label = "Holiday" if is_holiday else "Weekend"
        recs.append(
            {
                "category": f"{day_label} Leisure Rhythm",
                "priority": "Medium",
                "recommendation": (
                    f"Expect a single midday demand concentration (~{midday_sum:,.0f} rentals between "
                    "11:00 and 16:00 rather than early-morning commute spikes). Align crew shifts accordingly."
                ),
            }
        )

    # 3. Lowest-demand maintenance window (measurable off-peak scheduling)
    m_start, m_end, m_sum = _find_lowest_demand_window(f_df, window_hours=4)
    recs.append(
        {
            "category": "Maintenance Window Scheduling",
            "priority": "Low" if pct_change > -15.0 else "Medium",
            "recommendation": (
                f"Schedule preventive fleet repairs and battery/dock inspections during {m_start:02d}:00–"
                f"{m_end:02d}:59 (projected total across this 4h block: ~{m_sum:,.0f} rentals"
                f"{f', {abs(pct_change):.1f}% below benchmark overall' if pct_change <= -15.0 else ''})."
            ),
        }
    )

    # 4. Volume surge or uncertainty-aware caution
    if has_warnings:
        warning_titles = ", ".join(w["type"] for w in uncertainty_info["ood_warnings"])
        recs.append(
            {
                "category": "Conservative Uncertainty Planning",
                "priority": "High",
                "recommendation": (
                    f"Flagged condition ({warning_titles}) with empirical daily band "
                    f"{uncertainty_info['daily_low']:,.0f}–{uncertainty_info['daily_high']:,.0f} bikes. "
                    "Delay aggressive fleet shifts until morning actual checkouts confirm the trajectory."
                ),
            }
        )
    elif pct_change >= 15.0:
        recs.append(
            {
                "category": "High-Volume Turnaround",
                "priority": "High",
                "recommendation": (
                    f"Forecasted daily volume ({pred_total:,.0f} bikes) is {pct_change:.1f}% above the "
                    "comparable historical benchmark. Expedite repair-queue turnaround to maximize active fleet."
                ),
            }
        )
    else:
        recs.append(
            {
                "category": "Capacity & Weather Contingency",
                "priority": "Low",
                "recommendation": (
                    f"Plan system capacity around {pred_total:,.0f} expected rentals "
                    f"(validation-based 80% range: {uncertainty_info['daily_low']:,.0f}–"
                    f"{uncertainty_info['daily_high']:,.0f}), retaining buffer for unmodeled weather shifts."
                ),
            }
        )

    return recs
