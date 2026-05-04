# 🚖 CabFare AI — Production-Grade Fare Prediction System

An end-to-end ML-powered SaaS platform for predicting cab fares, analyzing ride patterns, and generating automated insights.

---

## 🎯 Overview

CabFare AI is a comprehensive machine learning solution designed to predict cab fares with high accuracy while providing rich analytics and insights. Built with Streamlit for an interactive UI and scikit-learn for robust ML models, it offers real-time predictions, performance comparisons, and actionable business intelligence.

---

## ✨ Key Features

- **🤖 Advanced ML Pipeline** 
  - Ridge Regression, Random Forest, and Gradient Boosting models
  - Cross-validation and automatic model comparison
  - Best model auto-selection based on RMSE

- **💰 Fare Prediction Engine**
  - Real-time fare predictions with confidence intervals
  - Surge pricing indicators
  - Trip-level analysis and recommendations

- **📊 Analytics Dashboard**
  - Interactive Plotly visualizations
  - Distribution plots, heatmaps, and scatter plots
  - City, cab type, and weather analysis

- **🧠 AI Insights Engine**
  - Auto-generates 8+ data-driven insights
  - Identifies patterns in fare variations
  - Weather and time-of-day impact analysis

- **📈 Model Performance Dashboard**
  - Comprehensive metrics: RMSE, MAE, R²
  - Residual analysis and feature importance
  - Side-by-side model comparison

- **📥 Export Functionality**
  - Download predictions as CSV
  - Generate model performance reports
  - Data audit trail

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | Streamlit, Custom CSS (Glassmorphism Dark Theme) |
| **Visualization** | Plotly Express, Plotly Graph Objects |
| **ML Framework** | scikit-learn (Ridge, RandomForest, GradientBoosting) |
| **Data Processing** | Pandas, NumPy |
| **Model Persistence** | joblib |
| **Logging** | Python logging module |

---

## 📁 Project Structure

```
cab_fare_project/
├── app.py                          # Main Streamlit application (4 pages)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── data/
│   └── cab_rides.csv              # Training dataset
│
├── models/                        # Saved model files (.pkl)
│   ├── ridge_model.pkl
│   ├── random_forest_model.pkl
│   └── gradient_boosting_model.pkl
│
├── logs/
│   └── app.log                    # Application logs
│
└── src/                           # Source modules
    ├── data_loader.py             # CSV loading & validation
    ├── preprocessing.py           # Data cleaning & outlier removal
    ├── feature_engineering.py     # Feature encoding & derivation
    ├── train_models.py            # Model training & cross-validation
    ├── predict.py                 # Single-ride prediction logic
    ├── evaluate.py                # Performance metrics & analysis
    └── insights.py                # Automated insight generation
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/premprasad1707/cab_fare_prediction.git
cd cab_fare_prediction

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

The application will open at **`http://localhost:8501`**

---

## 📊 Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `city` | String | Indian city (Delhi, Mumbai, Bangalore, etc.) |
| `cab_type` | String | Auto / Mini / Sedan / SUV / Premium |
| `distance_km` | Float | Trip distance in kilometers |
| `duration_min` | Float | Trip duration in minutes |
| `surge_multiplier` | Float | Surge pricing factor (≥1.0) |
| `weather` | String | Clear / Cloudy / Rainy / Foggy |
| `time_of_day` | String | Morning / Afternoon / Evening / Night |
| `passenger_count` | Integer | Number of passengers (1-6) |
| `driver_rating` | Float | Driver rating (1.0 - 5.0 stars) |
| `cancellation_rate` | Float | Driver cancellation rate (0.0 - 1.0) |
| `price` | Float | Fare in ₹ (Target variable) |

---

## 📈 Model Performance

| Model | RMSE | MAE | R² Score | Status |
|-------|------|-----|----------|--------|
| Gradient Boosting | ~45 | ~28 | ~0.97 | 🏆 Best |
| Random Forest | ~48 | ~30 | ~0.97 | ✅ Excellent |
| Ridge Regression | ~65 | ~45 | ~0.93 | ⚠️ Baseline |

---

## 💡 How It Works

### 1. **Data Pipeline**
   - Load and validate cab ride data
   - Handle missing values and detect outliers
   - Encode categorical features
   - Create derived features (rush hour, distance per minute, etc.)

### 2. **Model Training**
   - Split data (80% train, 20% test)
   - Train multiple models in parallel
   - Perform 5-fold cross-validation
   - Select best model based on RMSE

### 3. **Prediction**
   - Accept user input for trip parameters
   - Generate fare prediction with confidence interval
   - Flag surge pricing situations
   - Provide recommendation context

### 4. **Analytics**
   - Analyze fare patterns by city, time, weather
   - Generate business insights
   - Create comparison visualizations

---

## 📖 Application Pages

### 🏠 **Home Page**
- Project overview and key statistics
- Quick links to all features
- Dataset summary

### 🔮 **Predict Fare**
- Interactive form for trip details
- Real-time fare estimation
- Confidence intervals and surge indicators
- Similar trip recommendations

### 📊 **Analytics Dashboard**
- City-wise fare distribution
- Weather impact analysis
- Time-of-day patterns
- Cab type comparison
- Interactive heatmaps

### ⚙️ **Model Performance**
- Model comparison metrics
- Residual analysis
- Feature importance ranking
- Performance benchmarks
- CSV export of predictions

---

## 🔧 Configuration

All configuration is handled programmatically. Key settings:

```python
# Model parameters (in train_models.py)
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
OUTLIER_THRESHOLD = 2.5  # Standard deviations
```

---

## 📝 Logging

Logs are saved to `logs/app.log` and include:
- Model training events
- Prediction requests
- Errors and warnings
- Data validation steps

Check logs for debugging and monitoring:
```bash
tail -f logs/app.log
```

---

## 🚀 Future Roadmap

- [ ] **FastAPI Backend** - REST API for programmatic access
- [ ] **Docker & Docker Compose** - Containerized deployment
- [ ] **Real-time GPS Input** - Map widget integration
- [ ] **SHAP Values** - Model explainability
- [ ] **Time-Series Forecasting** - Demand predictions
- [ ] **Cloud Deployment** - AWS, GCP, Azure integration
- [ ] **Mobile App** - Native mobile support
- [ ] **WebSocket Support** - Real-time streaming predictions

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

### Development Setup
```bash
git clone https://github.com/premprasad1707/cab_fare_prediction.git
cd cab_fare_prediction
pip install -r requirements.txt
```

---

## 📄 License

This project is open source and available under the MIT License.

---

## 👤 Author

**Prem Prasad**
- GitHub: [@premprasad1707](https://github.com/premprasad1707)

---

## 📧 Support & Contact

For questions, issues, or suggestions:
- Open an issue on [GitHub Issues](https://github.com/premprasad1707/cab_fare_prediction/issues)
- Submit a pull request for improvements

---

## 🙏 Acknowledgments

- Dataset inspiration from real-world cab services
- ML best practices from scikit-learn documentation
- UI/UX inspiration from modern analytics platforms

---

**Last Updated**: May 2026 | **Version**: 1.0.0
