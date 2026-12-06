"""Tests for dataset loading, preprocessing, and chronological splitting."""

from __future__ import annotations

import pandas as pd

from src.config import TEST_DAYS, VAL_DAYS
from src.data_preprocessing import (
    get_chronological_splits,
    load_raw_data,
    preprocess_hourly_data,
)


def test_load_raw_data_schema_and_bounds() -> None:
    df = load_raw_data()
    assert len(df) == 17379
    assert df["dteday"].min() == "2011-01-01"
    assert df["dteday"].max() == "2012-12-31"
    assert (df["cnt"] >= 0).all()
    assert df["timestamp"].is_monotonic_increasing


def test_preprocess_hourly_grid_continuity() -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    # 731 days * 24 hours = 17,544 continuous hourly slots
    assert len(hourly_df) == 731 * 24
    diffs = hourly_df["timestamp"].diff().dropna()
    assert (diffs == pd.Timedelta(hours=1)).all()
    assert int(hourly_df["is_observed"].sum()) == 17379


def test_chronological_splits_reserve_final_28_days() -> None:
    raw_df = load_raw_data()
    hourly_df = preprocess_hourly_data(raw_df)
    splits = get_chronological_splits(hourly_df, test_days=TEST_DAYS, val_days=VAL_DAYS)

    assert len(splits.test_dates) == 28
    assert len(splits.val_dates) == 28
    assert splits.train_end_date < splits.val_start_date
    assert splits.val_end_date < splits.test_start_date
    assert splits.test_start_date.strftime("%Y-%m-%d") == "2012-12-04"
    assert splits.test_end_date.strftime("%Y-%m-%d") == "2012-12-31"
