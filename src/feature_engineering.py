"""Forecast-origin-safe feature engineering for BikeShare AI.

All historical lags and rolling statistics for a target day D are anchored strictly
before the forecast origin (D 00:00:00). Actual weather and sub-counts on day D
are never used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON_HOURS, WARMUP_DAYS
from src.data_preprocessing import build_calendar_frame, extract_observed_holidays

FEATURE_COLUMNS: tuple[str, ...] = (
    "hr",
    "hr_sin",
    "hr_cos",
    "dow",
    "dow_sin",
    "dow_cos",
    "mnth",
    "mnth_sin",
    "mnth_cos",
    "is_weekend",
    "holiday",
    "workingday",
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


def _add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sine/cosine cyclical encodings for hour, day of week, and month."""
    out = df.copy()
    out["hr_sin"] = np.sin(2.0 * np.pi * out["hr"] / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * out["hr"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dow"] / 7.0)
    out["mnth_sin"] = np.sin(2.0 * np.pi * (out["mnth"] - 1) / 12.0)
    out["mnth_cos"] = np.cos(2.0 * np.pi * (out["mnth"] - 1) / 12.0)
    return out


def _observed_history_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean mask of genuinely observed records (preserving genuine zeros)."""
    if "is_observed" in df.columns:
        return df["is_observed"].fillna(False).astype(bool) & df["cnt"].notna()
    return df["cnt"].notna()


def build_forecast_features(
    history_df: pd.DataFrame,
    forecast_origin: pd.Timestamp | str,
    holiday_dates: set[str] | None = None,
) -> pd.DataFrame:
    """Build the 24-row forecast feature matrix for [forecast_origin, forecast_origin + 24h).

    Strictly filters `history_df` to `timestamp < forecast_origin` and computes all
    lags and rolling statistics solely from genuinely observed records (`is_observed == True`
    and non-NaN `cnt`) so missing timestamps never masquerade as zero demand.
    """
    origin = pd.Timestamp(forecast_origin).normalize()
    avail_all = history_df.loc[history_df["timestamp"] < origin].sort_values("timestamp")
    if avail_all.empty:
        raise ValueError(f"No historical records available before forecast origin {origin}.")

    avail = avail_all.loc[_observed_history_mask(avail_all)].copy()
    if avail.empty:
        raise ValueError(f"No genuinely observed historical records available before {origin}.")

    if holiday_dates is None:
        if "holiday" in avail_all.columns and "dteday" in avail_all.columns:
            holiday_dates = extract_observed_holidays(avail_all)
        else:
            holiday_dates = None

    target_timestamps = pd.date_range(
        start=origin, periods=FORECAST_HORIZON_HOURS, freq="h"
    )
    target_df = build_calendar_frame(target_timestamps, holiday_dates=holiday_dates)
    target_df = _add_cyclical_features(target_df)

    # Fast lookup dictionary from observed timestamp -> cnt (strictly < origin, genuine zeros preserved)
    ts_to_cnt = dict(zip(avail["timestamp"], avail["cnt"].astype(float)))
    global_mean = float(avail["cnt"].mean())

    # Origin-level recent observed windows (with safe observed fallbacks if recent window is empty)
    w_24h = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(hours=24), "cnt"]
    w_168h = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(hours=168), "cnt"]
    w_3h = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(hours=3), "cnt"]

    origin_last_168h_mean = float(w_168h.mean()) if not w_168h.empty else global_mean
    origin_last_24h_mean = float(w_24h.mean()) if not w_24h.empty else origin_last_168h_mean
    origin_last_24h_std = float(w_24h.std(ddof=0)) if len(w_24h) > 1 else 0.0
    origin_last_3h_mean = float(w_3h.mean()) if not w_3h.empty else origin_last_24h_mean

    # Pre-slice observed 7-day and 28-day windows strictly before origin
    w_7d = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(days=7)]
    w_28d = avail.loc[avail["timestamp"] >= origin - pd.Timedelta(days=28)]

    hr_all_mean = avail.groupby("hr")["cnt"].mean().to_dict()
    hr_7d_mean = w_7d.groupby("hr")["cnt"].mean().to_dict()
    hr_28d_mean = w_28d.groupby("hr")["cnt"].mean().to_dict()
    hr_daytype_28d_mean = w_28d.groupby(["hr", "workingday"])["cnt"].mean().to_dict()
    hr_daytype_28d_std = w_28d.groupby(["hr", "workingday"])["cnt"].std(ddof=0).to_dict()

    lag_24 = []
    lag_48 = []
    lag_168 = []
    lag_336 = []
    sh_7d_mean = []
    sh_28d_mean = []
    sh_dt_28d_mean = []
    sh_dt_28d_std = []

    for row in target_df.itertuples(index=False):
        ts = row.timestamp
        hr = int(row.hr)
        wday = int(row.workingday)

        h_all = float(hr_all_mean.get(hr, global_mean))
        h28 = float(hr_28d_mean.get(hr, h_all))
        h7 = float(hr_7d_mean.get(hr, h28))
        dt_mean = float(hr_daytype_28d_mean.get((hr, wday), h28))
        dt_std = float(hr_daytype_28d_std.get((hr, wday), 0.0))
        if np.isnan(dt_std):
            dt_std = 0.0

        # Exact observed lag lookups with observed historical fallbacks
        lag_24.append(float(ts_to_cnt.get(ts - pd.Timedelta(hours=24), h7)))
        lag_48.append(float(ts_to_cnt.get(ts - pd.Timedelta(hours=48), h7)))
        lag_168.append(float(ts_to_cnt.get(ts - pd.Timedelta(hours=168), dt_mean)))
        lag_336.append(float(ts_to_cnt.get(ts - pd.Timedelta(hours=336), dt_mean)))
        sh_7d_mean.append(h7)
        sh_28d_mean.append(h28)
        sh_dt_28d_mean.append(dt_mean)
        sh_dt_28d_std.append(dt_std)

    target_df["lag_24h"] = lag_24
    target_df["lag_48h"] = lag_48
    target_df["lag_168h"] = lag_168
    target_df["lag_336h"] = lag_336
    target_df["same_hour_7d_mean"] = sh_7d_mean
    target_df["same_hour_28d_mean"] = sh_28d_mean
    target_df["same_hour_daytype_28d_mean"] = sh_dt_28d_mean
    target_df["same_hour_daytype_28d_std"] = sh_dt_28d_std
    target_df["origin_last_24h_mean"] = origin_last_24h_mean
    target_df["origin_last_24h_std"] = origin_last_24h_std
    target_df["origin_last_168h_mean"] = origin_last_168h_mean
    target_df["origin_last_3h_mean"] = origin_last_3h_mean

    return target_df


def build_feature_matrix_over_dates(
    hourly_df: pd.DataFrame,
    dates: list[pd.Timestamp] | tuple[pd.Timestamp, ...],
    holiday_dates: set[str] | None = None,
    observed_only: bool = True,
) -> pd.DataFrame:
    """Build leakage-free origin-anchored feature rows across a sequence of dates.

    Each date D uses `build_forecast_features` strictly truncated at `< D 00:00:00`,
    guaranteeing zero train-serve skew and identical logic to live forecasting.
    """
    if holiday_dates is None:
        holiday_dates = extract_observed_holidays(hourly_df)

    min_valid_date = hourly_df["date"].min() + pd.Timedelta(days=WARMUP_DAYS)
    frames: list[pd.DataFrame] = []

    # Pre-index actual targets by timestamp for attaching labels cleanly AFTER feature creation
    target_lookup = hourly_df.set_index("timestamp")[["cnt", "is_observed"]]

    for dt in dates:
        origin = pd.Timestamp(dt).normalize()
        if origin < min_valid_date:
            continue
        feat_df = build_forecast_features(
            hourly_df, forecast_origin=origin, holiday_dates=holiday_dates
        )
        feat_df["cnt"] = feat_df["timestamp"].map(target_lookup["cnt"]).astype(float)
        feat_df["is_observed"] = (
            feat_df["timestamp"].map(target_lookup["is_observed"]).fillna(False).astype(bool)
        )
        frames.append(feat_df)

    if not frames:
        raise ValueError("No valid dates remained after warmup filtering.")

    result = pd.concat(frames, ignore_index=True)
    if observed_only:
        result = result.loc[result["is_observed"]].reset_index(drop=True)
    return result
