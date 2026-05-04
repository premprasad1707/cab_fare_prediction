"""
evaluate.py - Model evaluation utilities
"""

import numpy as np
import pandas as pd


def metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        rows.append({
            "Model": name,
            "CV RMSE": res["cv_rmse"],
            "Test RMSE": res["test_rmse"],
            "Test MAE": res["test_mae"],
            "R² Score": res["r2"],
        })
    df = pd.DataFrame(rows).sort_values("Test RMSE")
    return df


def residuals(results: dict, model_name: str) -> tuple:
    res = results[model_name]
    y_test = res["y_test"]
    y_pred = res["y_pred"]
    residuals = y_test - y_pred
    return y_pred, residuals


def feature_importance(model, feature_cols: list) -> pd.DataFrame | None:
    """Extract feature importances if available."""
    # Handle Pipeline (Ridge)
    inner = model
    if hasattr(model, "named_steps"):
        inner = model.named_steps.get("model", model)

    if hasattr(inner, "feature_importances_"):
        imp = inner.feature_importances_
    elif hasattr(inner, "coef_"):
        imp = np.abs(inner.coef_)
    else:
        return None

    df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": imp
    }).sort_values("Importance", ascending=False)
    return df
