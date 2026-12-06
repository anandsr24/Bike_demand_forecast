"""Tests for forecast-origin-safe feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import EXCLUDED_FUTURE_COLUMNS
from src.data_preprocessing import extract_observed_holidays, load_raw_data, preprocess_hourly_data
from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_matrix_over_dates,
    build_forecast_features,
)


def test_feature_columns_exclude_weather_and_targets() -> None:
    for forbidden in EXCLUDED_FUTURE_COLUMNS:
        assert forbidden not in FEATURE_COLUMNS


def test_build_forecast_features_24h_shape_and_cyclical_bounds() -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)

    origin = pd.Timestamp("2012-12-10")
    feats = build_forecast_features(hourly_df, origin, holiday_dates=holidays)

    assert len(feats) == 24
    assert list(feats["hr"]) == list(range(24))
    assert (feats["hr_sin"].between(-1.0, 1.0)).all()
    assert (feats["hr_cos"].between(-1.0, 1.0)).all()
    assert not feats[list(FEATURE_COLUMNS)].isna().any().any()


def test_batch_and_single_origin_features_match_exactly() -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    holidays = extract_observed_holidays(raw_df)

    sample_dates = [pd.Timestamp("2012-11-15"), pd.Timestamp("2012-12-20")]
    batch_df = build_feature_matrix_over_dates(
        hourly_df, sample_dates, holiday_dates=holidays, observed_only=False
    )

    for dt in sample_dates:
        single_df = build_forecast_features(
            hourly_df.loc[hourly_df["timestamp"] < dt], dt, holiday_dates=holidays
        )
        sub_batch = batch_df.loc[batch_df["date"] == dt].reset_index(drop=True)
        assert np.allclose(
            single_df[list(FEATURE_COLUMNS)].to_numpy(),
            sub_batch[list(FEATURE_COLUMNS)].to_numpy(),
        )
