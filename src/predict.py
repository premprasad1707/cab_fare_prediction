"""
predict.py - Single-ride fare prediction with confidence & surge indicator
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

PEAK_HOURS = {"Morning", "Evening"}
CITY_TIER = {
    "Mumbai": 3, "Delhi": 3, "Bangalore": 2,
    "Hyderabad": 2, "Chennai": 2, "Kolkata": 2, "Pune": 1
}
CAB_RANK = {"Auto": 1, "Mini": 2, "Sedan": 3, "SUV": 4, "Premium": 5}
WEATHER_SEVERITY = {"Clear": 0, "Cloudy": 1, "Foggy": 2, "Rainy": 3}


def build_feature_vector(
    distance_km: float,
    duration_min: float,
    surge_multiplier: float,
    passenger_count: int,
    driver_rating: float,
    cancellation_rate: float,
    time_of_day: str,
    city: str,
    cab_type: str,
    weather: str,
) -> np.ndarray:
    is_peak_hour = int(time_of_day in PEAK_HOURS)
    is_night = int(time_of_day == "Night")
    city_tier = CITY_TIER.get(city, 1)
    cab_rank = CAB_RANK.get(cab_type, 2)
    weather_severity = WEATHER_SEVERITY.get(weather, 0)
    speed_kmh = distance_km / max(duration_min / 60, 0.1)
    surge_x_peak = surge_multiplier * is_peak_hour
    distance_x_surge = distance_km * surge_multiplier
    city_cab_interaction = city_tier * cab_rank

    return np.array([[
        distance_km, duration_min, surge_multiplier, passenger_count,
        driver_rating, cancellation_rate, is_peak_hour, is_night,
        city_tier, cab_rank, weather_severity, speed_kmh,
        surge_x_peak, distance_x_surge, city_cab_interaction
    ]])


def surge_label(surge_multiplier: float) -> str:
    if surge_multiplier >= 1.8:
        return "🔴 High"
    elif surge_multiplier >= 1.3:
        return "🟡 Medium"
    return "🟢 Low"


def confidence_score(model, X: np.ndarray, results: dict, best_name: str) -> float:
    """Estimate confidence based on model R² — simple proxy."""
    r2 = results[best_name]["r2"]
    return round(max(0.5, min(0.99, r2)), 2)


def predict_fare(model, X: np.ndarray) -> float:
    pred = model.predict(X)[0]
    return round(max(pred, 0), 2)
