"""Data loading, validation, hourly grid alignment, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DATA_PATH, EXTENDED_US_HOLIDAYS, TEST_DAYS, VAL_DAYS

REQUIRED_RAW_COLUMNS = {
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
}


@dataclass(frozen=True)
class ChronologicalSplits:
    """Exact date and timestamp boundaries for chronological train/val/test."""

    min_date: pd.Timestamp
    train_end_date: pd.Timestamp
    val_start_date: pd.Timestamp
    val_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp
    train_dates: tuple[pd.Timestamp, ...]
    val_dates: tuple[pd.Timestamp, ...]
    test_dates: tuple[pd.Timestamp, ...]

    @property
    def val_start_ts(self) -> pd.Timestamp:
        return self.val_start_date

    @property
    def test_start_ts(self) -> pd.Timestamp:
        return self.test_start_date


def load_raw_data(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the raw UCI Bike Sharing hourly dataset."""
    path = Path(data_path) if data_path is not None else DATA_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place UCI 'hour.csv' at data/hour.csv."
        )

    df = pd.read_csv(path)
    missing_cols = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    if (df["cnt"] < 0).any():
        raise ValueError("Target variable 'cnt' contains negative values.")

    df = df.copy()
    df["date"] = pd.to_datetime(df["dteday"])
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def extract_observed_holidays(raw_df: pd.DataFrame) -> set[str]:
    """Return the set of YYYY-MM-DD holiday dates recorded in the dataset."""
    holidays = raw_df.loc[raw_df["holiday"] == 1, "dteday"].astype(str).unique()
    return set(holidays) | set(EXTENDED_US_HOLIDAYS)


def build_calendar_frame(
    timestamps: Iterable[pd.Timestamp],
    holiday_dates: set[str] | None = None,
) -> pd.DataFrame:
    """Construct deterministic calendar features for any iterable of hourly timestamps.

    Uses only calendar information known in advance of forecast origin.
    """
    ts_index = pd.DatetimeIndex(pd.to_datetime(list(timestamps)))
    holidays_set = holiday_dates if holiday_dates is not None else set(EXTENDED_US_HOLIDAYS)

    date_strs = ts_index.strftime("%Y-%m-%d")
    dow = ts_index.dayofweek  # 0=Monday .. 6=Sunday
    is_weekend = (dow >= 5).astype(int)
    holiday = pd.Series(date_strs).isin(holidays_set).astype(int).to_numpy()
    workingday = ((is_weekend == 0) & (holiday == 0)).astype(int)

    return pd.DataFrame(
        {
            "timestamp": ts_index,
            "dteday": date_strs,
            "date": ts_index.normalize(),
            "hr": ts_index.hour.astype(int),
            "dow": dow.astype(int),
            "mnth": ts_index.month.astype(int),
            "is_weekend": is_weekend.astype(int),
            "holiday": holiday.astype(int),
            "workingday": workingday.astype(int),
        }
    )


def preprocess_hourly_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Align raw UCI hourly records onto a complete continuous hourly grid.

    UCI `hour.csv` omits hours with zero recorded rentals or brief outages
    (e.g., 2012-12-24 04:00, 2012-12-25 03:00, and Hurricane Sandy 2012-10-29).
    Aligning to a complete 1-hour grid guarantees exact temporal lag offsets
    (e.g., 24h, 168h) without row-shift distortion, while `is_observed` marks
    which hours were actually present in `hour.csv` so evaluation compares
    only against real observed ground-truth records.
    """
    holiday_dates = extract_observed_holidays(raw_df)
    start_ts = raw_df["date"].min()
    end_ts = raw_df["date"].max() + pd.Timedelta(hours=23)
    full_grid = pd.date_range(start=start_ts, end=end_ts, freq="h")

    cal_df = build_calendar_frame(full_grid, holiday_dates=holiday_dates)

    obs = raw_df[["timestamp", "cnt", "casual", "registered"]].copy()
    obs["is_observed"] = True

    merged = cal_df.merge(obs, on="timestamp", how="left")
    merged["is_observed"] = merged["is_observed"].fillna(False).astype(bool)
    # Keep unobserved target counts as NaN so missing timestamps are never mistaken for genuine zeros
    merged["cnt_observed"] = merged["cnt"].astype(float)
    merged["cnt"] = merged["cnt_observed"]
    merged["casual"] = merged["casual"].astype(float)
    merged["registered"] = merged["registered"].astype(float)

    return merged.sort_values("timestamp").reset_index(drop=True)


def get_chronological_splits(
    hourly_df: pd.DataFrame,
    test_days: int = TEST_DAYS,
    val_days: int = VAL_DAYS,
) -> ChronologicalSplits:
    """Compute strictly chronological train / validation / test date boundaries."""
    unique_dates = tuple(pd.to_datetime(sorted(hourly_df["date"].unique())))
    total_days = len(unique_dates)
    if total_days <= test_days + val_days + 30:
        raise ValueError(
            f"Not enough days ({total_days}) for test_days={test_days} and val_days={val_days}."
        )

    test_dates = unique_dates[-test_days:]
    val_dates = unique_dates[-(test_days + val_days) : -test_days]
    train_dates = unique_dates[: -(test_days + val_days)]

    return ChronologicalSplits(
        min_date=train_dates[0],
        train_end_date=train_dates[-1],
        val_start_date=val_dates[0],
        val_end_date=val_dates[-1],
        test_start_date=test_dates[0],
        test_end_date=test_dates[-1],
        train_dates=train_dates,
        val_dates=val_dates,
        test_dates=test_dates,
    )
