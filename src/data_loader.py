"""
data_loader.py - Load and validate raw cab rides data
"""

import pandas as pd
import logging
import os

logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data with basic validation."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} rows from {filepath}")

    required_cols = [
        "city", "cab_type", "distance_km", "duration_min",
        "surge_multiplier", "weather", "time_of_day",
        "passenger_count", "driver_rating", "cancellation_rate", "price"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"Columns: {list(df.columns)}")
    return df
