"""
feature_engineering.py - Create model features from cleaned data
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

PEAK_HOURS = {"Morning", "Evening"}  # rush hour proxies
CITY_TIER = {
    "Mumbai": 3, "Delhi": 3, "Bangalore": 2,
    "Hyderabad": 2, "Chennai": 2, "Kolkata": 2, "Pune": 1
}
CAB_RANK = {"Auto": 1, "Mini": 2, "Sedan": 3, "SUV": 4, "Premium": 5}
WEATHER_SEVERITY = {"Clear": 0, "Cloudy": 1, "Foggy": 2, "Rainy": 3}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Categorical encodings
    df["is_peak_hour"] = df["time_of_day"].isin(PEAK_HOURS).astype(int)
    df["is_night"] = (df["time_of_day"] == "Night").astype(int)
    df["city_tier"] = df["city"].map(CITY_TIER).fillna(1).astype(int)
    df["cab_rank"] = df["cab_type"].map(CAB_RANK).fillna(2).astype(int)
    df["weather_severity"] = df["weather"].map(WEATHER_SEVERITY).fillna(0).astype(int)

    # Derived features
    df["speed_kmh"] = df["distance_km"] / (df["duration_min"] / 60).clip(lower=0.1)
    df["fare_per_km"] = df["price"] / df["distance_km"].clip(lower=0.1)
    df["surge_x_peak"] = df["surge_multiplier"] * df["is_peak_hour"]
    df["distance_x_surge"] = df["distance_km"] * df["surge_multiplier"]
    df["city_cab_interaction"] = df["city_tier"] * df["cab_rank"]

    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


FEATURE_COLS = [
    "distance_km", "duration_min", "surge_multiplier", "passenger_count",
    "driver_rating", "cancellation_rate", "is_peak_hour", "is_night",
    "city_tier", "cab_rank", "weather_severity", "speed_kmh",
    "surge_x_peak", "distance_x_surge", "city_cab_interaction"
]

TARGET_COL = "price"
