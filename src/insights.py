"""
insights.py - Auto-generate human-readable insights from data
"""

import pandas as pd
import numpy as np


def generate_insights(df: pd.DataFrame) -> list[str]:
    insights = []

    # Peak hour impact
    peak_avg = df[df["is_peak_hour"] == 1]["price"].mean()
    off_peak_avg = df[df["is_peak_hour"] == 0]["price"].mean()
    pct = ((peak_avg - off_peak_avg) / off_peak_avg * 100)
    insights.append(
        f"🕐 **Peak Hour Pricing**: Fares during peak hours (Morning/Evening) are "
        f"**{abs(pct):.1f}% {'higher' if pct > 0 else 'lower'}** than off-peak hours "
        f"(₹{peak_avg:.0f} vs ₹{off_peak_avg:.0f} avg)."
    )

    # Night pricing
    night_avg = df[df["is_night"] == 1]["price"].mean()
    day_avg = df[df["is_night"] == 0]["price"].mean()
    pct_n = ((night_avg - day_avg) / day_avg * 100)
    insights.append(
        f"🌙 **Night Rides**: Night fares average ₹{night_avg:.0f}, "
        f"**{abs(pct_n):.1f}% {'higher' if pct_n > 0 else 'lower'}** than daytime rides."
    )

    # Distance correlation
    corr = df["distance_km"].corr(df["price"])
    insights.append(
        f"📏 **Distance Impact**: Distance and fare have a **{corr:.2f} correlation**. "
        f"Longer trips are the strongest driver of higher fares."
    )

    # Weather impact
    weather_avg = df.groupby("weather")["price"].mean().sort_values(ascending=False)
    top_weather = weather_avg.index[0]
    bottom_weather = weather_avg.index[-1]
    insights.append(
        f"🌧️ **Weather Effect**: Rides in **{top_weather}** weather cost the most "
        f"(₹{weather_avg[top_weather]:.0f} avg) vs **{bottom_weather}** "
        f"(₹{weather_avg[bottom_weather]:.0f} avg)."
    )

    # Cab type comparison
    cab_avg = df.groupby("cab_type")["price"].mean().sort_values(ascending=False)
    insights.append(
        f"🚗 **Premium vs Budget**: {cab_avg.index[0]} rides cost ₹{cab_avg.iloc[0]:.0f} on average, "
        f"nearly **{cab_avg.iloc[0]/cab_avg.iloc[-1]:.1f}×** more than "
        f"{cab_avg.index[-1]} rides (₹{cab_avg.iloc[-1]:.0f})."
    )

    # Surge multiplier
    high_surge = df[df["surge_multiplier"] >= 1.5]["price"].mean()
    low_surge = df[df["surge_multiplier"] < 1.2]["price"].mean()
    if not np.isnan(high_surge) and not np.isnan(low_surge):
        insights.append(
            f"⚡ **Surge Pricing**: High surge rides (≥1.5×) average ₹{high_surge:.0f}, "
            f"**{high_surge/low_surge:.1f}×** more than no-surge rides (₹{low_surge:.0f})."
        )

    # City comparison
    city_avg = df.groupby("city")["price"].mean().sort_values(ascending=False)
    insights.append(
        f"🏙️ **City Rankings**: **{city_avg.index[0]}** has the highest avg fare "
        f"(₹{city_avg.iloc[0]:.0f}), while **{city_avg.index[-1]}** is the most affordable "
        f"(₹{city_avg.iloc[-1]:.0f})."
    )

    # Driver rating effect
    high_rating = df[df["driver_rating"] >= 4.5]["price"].mean()
    low_rating = df[df["driver_rating"] < 3.5]["price"].mean()
    insights.append(
        f"⭐ **Driver Rating**: Top-rated drivers (≥4.5★) charge ₹{high_rating:.0f} avg "
        f"vs ₹{low_rating:.0f} for lower-rated drivers — premium service commands higher fares."
    )

    return insights
