# 🚖 CabFare AI — Production-Grade Fare Prediction System

An end-to-end ML-powered SaaS platform for predicting cab fares, analyzing ride patterns, and generating automated insights.

---

## Features

- **ML Pipeline**: Ridge Regression, Random Forest, Gradient Boosting — trained, cross-validated, and compared automatically
- **Best Model Auto-Selection**: Picks the lowest-RMSE model for live predictions
- **Fare Prediction UI**: Input trip details, get predicted fare + confidence + surge indicator
- **Analytics Dashboard**: Interactive Plotly charts — distributions, heatmaps, scatter plots
- **AI Insights Engine**: Auto-generates 8+ data-driven insights about fare patterns
- **Model Performance Page**: RMSE/MAE/R² comparison, residual plots, feature importance
- **Export**: Download predictions and model reports as CSV

---

## Tech Stack

| Layer | Tools |
|---|---|
| Frontend | Streamlit, custom CSS (glassmorphism dark theme) |
| Visualization | Plotly Express, Plotly Graph Objects |
| ML | scikit-learn (Ridge, RandomForest, GradientBoosting) |
| Data | Pandas, NumPy |
| Persistence | joblib |

---

## Project Structure

```
cab_fare_project/
├── app.py                  # Streamlit app (4 pages)
├── requirements.txt
├── README.md
├── data/
│   └── cab_rides.csv
├── models/                 # Saved .pkl files (auto-created)
├── logs/
│   └── app.log
└── src/
    ├── data_loader.py      # Load + validate CSV
    ├── preprocessing.py    # Clean, remove outliers
    ├── feature_engineering.py  # Encode + derive features
    ├── train_models.py     # Train, CV, save models
    ├── predict.py          # Single-ride prediction
    ├── evaluate.py         # Metrics, residuals, feature importance
    └── insights.py         # Auto-generate insights
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Dataset Columns

| Column | Description |
|---|---|
| city | Indian city (Delhi, Mumbai, etc.) |
| cab_type | Auto / Mini / Sedan / SUV / Premium |
| distance_km | Trip distance |
| duration_min | Trip duration |
| surge_multiplier | Surge pricing factor (≥1.0) |
| weather | Clear / Cloudy / Rainy / Foggy |
| time_of_day | Morning / Afternoon / Evening / Night |
| passenger_count | Number of passengers |
| driver_rating | 1–5 star rating |
| cancellation_rate | Driver cancellation rate (0–1) |
| price | Fare in ₹ (target) |

---

## Model Performance (typical)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Gradient Boosting | ~45 | ~28 | ~0.97 |
| Random Forest | ~48 | ~30 | ~0.97 |
| Ridge Regression | ~65 | ~45 | ~0.93 |

---

## Future Improvements

- FastAPI backend for REST API deployment
- Docker + docker-compose for containerization
- Real-time GPS input via map widget
- SHAP values for explainability
- Time-series forecasting of demand patterns
- Cloud deployment (Render / AWS / GCP)
