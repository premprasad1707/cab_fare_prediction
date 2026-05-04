"""
app.py - AI-Powered Cab Fare Prediction System
Streamlit frontend with Dashboard, Prediction, Insights, and Model Performance pages.
"""

import os
import sys
import logging
import warnings

warnings.filterwarnings("ignore")

# ── path setup ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from data_loader import load_data
from preprocessing import preprocess
from feature_engineering import engineer_features, FEATURE_COLS, TARGET_COL
from train_models import train_all, load_best_model, load_feature_cols
from predict import build_feature_vector, predict_fare, surge_label, confidence_score
from evaluate import metrics_table, residuals, feature_importance
from insights import generate_insights

# ── logging ──────────────────────────────────────────────────────────────────
os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
logging.basicConfig(
    filename=os.path.join(BASE_DIR, "logs", "app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚖 CabFare AI",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Dark background */
.stApp { background: #0f1117; color: #e0e0e0; }
/* Sidebar */
[data-testid="stSidebar"] { background: #161b27 !important; }
/* Glass cards */
.glass-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}
.metric-big { font-size: 2.4rem; font-weight: 700; color: #60d394; }
.metric-label { font-size: 0.85rem; color: #9ca3af; letter-spacing: 0.05em; text-transform: uppercase; }
.badge-low    { background: #166534; color: #86efac; padding: 4px 12px; border-radius: 20px; font-weight: 600; }
.badge-medium { background: #92400e; color: #fcd34d; padding: 4px 12px; border-radius: 20px; font-weight: 600; }
.badge-high   { background: #7f1d1d; color: #fca5a5; padding: 4px 12px; border-radius: 20px; font-weight: 600; }
h1, h2, h3 { color: #f0f4ff !important; }
.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; border: none; border-radius: 10px;
    padding: 0.55rem 2.2rem; font-size: 1rem; font-weight: 600;
    transition: all 0.2s;
}
.stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }
div[data-testid="stMetric"] { background: rgba(255,255,255,0.04); border-radius: 12px; padding: 0.8rem 1rem; }
</style>
""", unsafe_allow_html=True)

DATA_PATH = os.path.join(BASE_DIR, "data", "cab_rides.csv")


# ── cached data pipeline ────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_pipeline():
    df_raw = load_data(DATA_PATH)
    df_clean = preprocess(df_raw)
    df_feat = engineer_features(df_clean)
    return df_raw, df_clean, df_feat


@st.cache_resource(show_spinner=False)
def get_trained_models(df_feat):
    results, best_name = train_all(df_feat, FEATURE_COLS, TARGET_COL)
    return results, best_name


# ── sidebar navigation ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚖 CabFare AI")
    st.caption("Production-Grade Fare Prediction")
    st.divider()
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "🔮 Prediction", "🧠 Insights", "📈 Model Performance"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Built with Streamlit · ML-Powered")

# ── load data ────────────────────────────────────────────────────────────────
with st.spinner("Loading data pipeline…"):
    df_raw, df_clean, df_feat = load_pipeline()

with st.spinner("Training models (cached after first run)…"):
    results, best_name = get_trained_models(df_feat)

best_model = load_best_model(best_name)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Ride Analytics Dashboard")
    st.caption(f"Dataset: {len(df_clean):,} rides across {df_clean['city'].nunique()} cities")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rides", f"{len(df_clean):,}")
    c2.metric("Avg Fare", f"₹{df_clean['price'].mean():.0f}")
    c3.metric("Avg Distance", f"{df_clean['distance_km'].mean():.1f} km")
    c4.metric("Best Model R²", f"{results[best_name]['r2']:.3f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Fare Distribution")
        fig = px.histogram(
            df_clean, x="price", nbins=60, color_discrete_sequence=["#667eea"],
            template="plotly_dark", labels={"price": "Fare (₹)"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Distance Distribution")
        fig = px.histogram(
            df_clean, x="distance_km", nbins=60, color_discrete_sequence=["#60d394"],
            template="plotly_dark", labels={"distance_km": "Distance (km)"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Distance vs Fare")
        sample = df_clean.sample(min(1000, len(df_clean)), random_state=42)
        fig = px.scatter(
            sample, x="distance_km", y="price", color="cab_type",
            template="plotly_dark", opacity=0.6,
            labels={"distance_km": "Distance (km)", "price": "Fare (₹)", "cab_type": "Type"},
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Avg Fare by Time of Day")
        tod_avg = df_clean.groupby("time_of_day")["price"].mean().reset_index()
        order = ["Morning", "Afternoon", "Evening", "Night"]
        tod_avg["time_of_day"] = pd.Categorical(tod_avg["time_of_day"], categories=order, ordered=True)
        tod_avg = tod_avg.sort_values("time_of_day")
        fig = px.bar(
            tod_avg, x="time_of_day", y="price", color="price",
            color_continuous_scale="Plasma", template="plotly_dark",
            labels={"time_of_day": "Time of Day", "price": "Avg Fare (₹)"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Avg Fare by City")
        city_avg = df_clean.groupby("city")["price"].mean().sort_values(ascending=True).reset_index()
        fig = px.bar(
            city_avg, y="city", x="price", orientation="h",
            color="price", color_continuous_scale="Viridis", template="plotly_dark",
            labels={"city": "", "price": "Avg Fare (₹)"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        st.subheader("Surge Multiplier Distribution")
        fig = px.box(
            df_clean, x="cab_type", y="surge_multiplier", color="cab_type",
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"cab_type": "Cab Type", "surge_multiplier": "Surge ×"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fare Heatmap: City × Cab Type")
    pivot = df_clean.pivot_table(values="price", index="city", columns="cab_type", aggfunc="mean")
    fig = px.imshow(
        pivot, text_auto=".0f", color_continuous_scale="RdYlGn",
        template="plotly_dark", aspect="auto",
        labels={"color": "Avg Fare (₹)"}
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Prediction":
    st.title("🔮 Fare Prediction")
    st.caption("Enter trip details to get an AI-powered fare estimate")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            city = st.selectbox("City", ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Pune"])
            cab_type = st.selectbox("Cab Type", ["Mini", "Sedan", "SUV", "Auto", "Premium"])
            passenger_count = st.slider("Passengers", 1, 6, 2)

        with col2:
            distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=100.0, value=8.0, step=0.5)
            duration_min = st.number_input("Duration (min)", min_value=1.0, max_value=300.0, value=25.0, step=1.0)
            surge_multiplier = st.slider("Surge Multiplier", 1.0, 3.0, 1.2, step=0.1)

        with col3:
            weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rainy", "Foggy"])
            time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
            driver_rating = st.slider("Driver Rating", 1.0, 5.0, 4.2, step=0.1)
            cancellation_rate = st.slider("Cancellation Rate", 0.0, 0.3, 0.1, step=0.01)

        submitted = st.form_submit_button("🚖 Predict Fare", use_container_width=True)

    if submitted:
        X = build_feature_vector(
            distance_km, duration_min, surge_multiplier, passenger_count,
            driver_rating, cancellation_rate, time_of_day, city, cab_type, weather
        )
        fare = predict_fare(best_model, X)
        conf = confidence_score(best_model, X, results, best_name)
        surge = surge_label(surge_multiplier)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("💰 Predicted Fare", f"₹{fare:,.2f}")
        r2.metric("🎯 Model Confidence", f"{conf*100:.0f}%")
        r3.metric("⚡ Surge Level", surge.split()[1])
        r4.metric("🚗 Model Used", best_name)

        st.markdown("---")
        st.subheader("Trip Summary")
        summary = pd.DataFrame({
            "Parameter": ["City", "Cab Type", "Distance", "Duration", "Passengers",
                          "Weather", "Time", "Surge ×", "Driver Rating"],
            "Value": [city, cab_type, f"{distance_km} km", f"{duration_min} min",
                      passenger_count, weather, time_of_day,
                      f"{surge_multiplier}×", f"{driver_rating}★"]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

        # Fare breakdown estimate
        st.subheader("Fare Component Estimate")
        base = distance_km * 12
        surge_add = base * (surge_multiplier - 1)
        cab_add = {"Auto": 0, "Mini": 0, "Sedan": base * 0.1, "SUV": base * 0.3, "Premium": base * 0.5}.get(cab_type, 0)
        weather_add = {"Clear": 0, "Cloudy": 5, "Foggy": 15, "Rainy": 25}.get(weather, 0)

        breakdown = pd.DataFrame({
            "Component": ["Base Fare", "Surge Premium", "Cab Type Premium", "Weather Charge"],
            "Amount (₹)": [round(base, 2), round(surge_add, 2), round(cab_add, 2), weather_add]
        })
        fig = px.bar(
            breakdown, x="Component", y="Amount (₹)", color="Amount (₹)",
            color_continuous_scale="Plasma", template="plotly_dark"
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        # Export
        export_df = pd.DataFrame([{
            "city": city, "cab_type": cab_type, "distance_km": distance_km,
            "duration_min": duration_min, "surge_multiplier": surge_multiplier,
            "passenger_count": passenger_count, "weather": weather,
            "time_of_day": time_of_day, "driver_rating": driver_rating,
            "cancellation_rate": cancellation_rate, "predicted_fare": fare,
            "confidence": conf, "surge_level": surge
        }])
        csv = export_df.to_csv(index=False)
        st.download_button("📥 Export Prediction CSV", csv, "prediction.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Insights":
    st.title("🧠 AI-Generated Insights")
    st.caption("Data-driven analysis of fare patterns and ride behavior")

    with st.spinner("Generating insights…"):
        insight_list = generate_insights(df_feat)

    for ins in insight_list:
        st.markdown(f"""<div class="glass-card">{ins}</div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Correlation Matrix")
    num_cols = ["price", "distance_km", "duration_min", "surge_multiplier",
                "passenger_count", "driver_rating", "cancellation_rate", "is_peak_hour"]
    corr = df_feat[num_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        template="plotly_dark", aspect="auto", zmin=-1, zmax=1
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Price by Weather & Cab Type")
        fig = px.box(
            df_clean, x="weather", y="price", color="cab_type",
            template="plotly_dark",
            labels={"weather": "Weather", "price": "Fare (₹)", "cab_type": "Type"},
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Surge × vs Fare")
        sample = df_clean.sample(min(1000, len(df_clean)), random_state=7)
        fig = px.scatter(
            sample, x="surge_multiplier", y="price", color="time_of_day",
            template="plotly_dark", opacity=0.65,
            labels={"surge_multiplier": "Surge ×", "price": "Fare (₹)"},
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.caption(f"Comparing {len(results)} models · Best: **{best_name}**")

    # Metrics table
    st.subheader("Model Comparison")
    mt = metrics_table(results)
    styled = mt.style.highlight_min(
        subset=["Test RMSE", "Test MAE", "CV RMSE"], color="#1e3a1e"
    ).highlight_max(subset=["R² Score"], color="#1e3a1e").format("{:.4f}", subset=mt.columns[1:])
    st.dataframe(mt, use_container_width=True, hide_index=True)

    # RMSE bar chart
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("RMSE Comparison")
        rmse_data = pd.DataFrame({
            "Model": list(results.keys()),
            "Test RMSE": [r["test_rmse"] for r in results.values()],
            "CV RMSE": [r["cv_rmse"] for r in results.values()],
        }).melt(id_vars="Model", var_name="Metric", value_name="Value")
        fig = px.bar(
            rmse_data, x="Model", y="Value", color="Metric", barmode="group",
            template="plotly_dark", color_discrete_sequence=["#667eea", "#60d394"],
            labels={"Value": "RMSE (₹)"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("R² Score Comparison")
        r2_data = pd.DataFrame({
            "Model": list(results.keys()),
            "R²": [r["r2"] for r in results.values()],
        })
        fig = px.bar(
            r2_data, x="Model", y="R²", color="R²",
            color_continuous_scale="Viridis", template="plotly_dark",
            labels={"R²": "R² Score"}
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # Residuals for best model
    st.subheader(f"Residual Analysis — {best_name}")
    y_pred, resid = residuals(results, best_name)
    y_test = results[best_name]["y_test"]

    col3, col4 = st.columns(2)
    with col3:
        fig = px.scatter(
            x=y_pred, y=resid, opacity=0.5, template="plotly_dark",
            color_discrete_sequence=["#f59e0b"],
            labels={"x": "Predicted Fare (₹)", "y": "Residual (₹)"}
        )
        fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.4)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          title="Residuals vs Predicted")
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.scatter(
            x=y_test, y=y_pred, opacity=0.4, template="plotly_dark",
            color_discrete_sequence=["#a78bfa"],
            labels={"x": "Actual Fare (₹)", "y": "Predicted Fare (₹)"}
        )
        mn, mx = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
        fig.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                      line=dict(color="white", dash="dash", width=1))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          title="Actual vs Predicted")
        st.plotly_chart(fig, use_container_width=True)

    # Residual histogram
    st.subheader("Residual Distribution")
    fig = px.histogram(
        x=resid, nbins=60, template="plotly_dark",
        color_discrete_sequence=["#34d399"],
        labels={"x": "Residual (₹)", "y": "Count"}
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.subheader(f"Feature Importance — {best_name}")
    fi = feature_importance(best_model, FEATURE_COLS)
    if fi is not None:
        fig = px.bar(
            fi.head(15), y="Feature", x="Importance", orientation="h",
            color="Importance", color_continuous_scale="Plasma",
            template="plotly_dark"
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance not available for this model type.")

    # Download model report
    report = mt.to_csv(index=False)
    st.download_button("📥 Download Model Report CSV", report, "model_report.csv", "text/csv")
