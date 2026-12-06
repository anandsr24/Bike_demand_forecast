"""Central configuration, logging setup, and constants for BikeShare AI."""

from __future__ import annotations

import logging
from pathlib import Path

# Project root resolved relative to this file (works regardless of cwd)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Reproducibility & Artifact Versioning
ARTIFACT_VERSION = "2.0.0"
RANDOM_SEED = 42

# Chronological evaluation protocol
TEST_DAYS = 28
VAL_DAYS = 28
WARMUP_DAYS = 28  # Days needed to populate 28-day / 336h rolling baselines cleanly
FORECAST_HORIZON_HOURS = 24

# Weather & target leakage columns explicitly excluded from forecast inputs
EXCLUDED_FUTURE_COLUMNS = (
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "weathersit",
    "casual",
    "registered",
    "cnt",
)

# Standard US Federal / DC holidays for extending calendar beyond 2012-12-31
EXTENDED_US_HOLIDAYS = {
    "2013-01-01",  # New Year's Day
    "2013-01-21",  # MLK Day
    "2013-02-18",  # Presidents' Day
    "2013-04-16",  # DC Emancipation Day
    "2013-05-27",  # Memorial Day
    "2013-07-04",  # Independence Day
    "2013-09-02",  # Labor Day
    "2013-10-14",  # Columbus Day
    "2013-11-11",  # Veterans Day
    "2013-11-28",  # Thanksgiving
    "2013-12-25",  # Christmas Day
}

MODEL_DISPLAY_NAMES = {
    "ml_hgb": "HistGradientBoosting (ML)",
    "ml_rf": "Random Forest (ML)",
    "classical_sar": "Classical Seasonal AR (Time-Series)",
    "seasonal_naive": "Seasonal Naive (Prev Week)",
}

ACTIVE_MODEL_KEYS = ("ml_hgb", "ml_rf", "classical_sar", "seasonal_naive")


def get_logger(name: str = "bikeshare_ai") -> logging.Logger:
    """Return a configured stream logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
