"""
train_models.py - Train, tune, and save ML models
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def get_models():
    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=4,
            n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            subsample=0.8, random_state=42
        ),
    }


def train_all(df: pd.DataFrame, feature_cols: list, target_col: str):
    """Train all models, compare, return best."""
    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = get_models()
    results = {}

    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)

        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                    scoring="neg_root_mean_squared_error")
        cv_rmse = -cv_scores.mean()

        y_pred = model.predict(X_test)
        test_rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        test_mae = np.mean(np.abs(y_test - y_pred))
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - ss_res / ss_tot

        results[name] = {
            "model": model,
            "cv_rmse": round(cv_rmse, 4),
            "test_rmse": round(test_rmse, 4),
            "test_mae": round(test_mae, 4),
            "r2": round(r2, 4),
            "y_test": y_test,
            "y_pred": y_pred
        }
        logger.info(f"  {name}: RMSE={test_rmse:.2f}, MAE={test_mae:.2f}, R²={r2:.4f}")

    # Select best by test RMSE
    best_name = min(results, key=lambda k: results[k]["test_rmse"])
    logger.info(f"Best model: {best_name}")

    # Save all models
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, res in results.items():
        safe_name = name.replace(" ", "_").lower()
        joblib.dump(res["model"], os.path.join(MODEL_DIR, f"{safe_name}.pkl"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))

    return results, best_name


def load_best_model(model_name: str):
    safe_name = model_name.replace(" ", "_").lower()
    path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
    return joblib.load(path)


def load_feature_cols():
    return joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
