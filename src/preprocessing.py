"""
preprocessing.py - Clean and validate cab rides data
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def remove_outliers_iqr(df: pd.DataFrame, col: str, factor: float = 1.5) -> pd.DataFrame:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    mask = (df[col] >= Q1 - factor * IQR) & (df[col] <= Q3 + factor * IQR)
    removed = (~mask).sum()
    logger.info(f"IQR outlier removal on '{col}': removed {removed} rows")
    return df[mask].copy()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing pipeline."""
    original_len = len(df)

    # Drop nulls
    df = df.dropna()
    logger.info(f"After dropna: {len(df)} rows")

    # Remove non-positive values
    df = df[df["price"] > 0]
    df = df[df["distance_km"] > 0]
    df = df[df["duration_min"] > 0]
    df = df[df["passenger_count"] > 0]
    df = df[df["driver_rating"].between(1, 5)]
    df = df[df["surge_multiplier"] >= 1.0]
    df = df[df["cancellation_rate"].between(0, 1)]

    # Outlier removal
    df = remove_outliers_iqr(df, "price", factor=3.0)
    df = remove_outliers_iqr(df, "distance_km", factor=3.0)

    df = df.reset_index(drop=True)
    logger.info(f"Preprocessing complete: {original_len} → {len(df)} rows")
    return df
