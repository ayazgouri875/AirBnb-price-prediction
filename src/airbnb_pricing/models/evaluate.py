"""Evaluation metrics for log-price and dollar-space predictions."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error


def evaluate_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Compute regression metrics in both log1p space and original USD space."""
    y_true_usd = np.expm1(y_true_log)
    # Clip extreme log predictions to avoid overflow when exponentiating
    y_pred_usd = np.expm1(np.clip(y_pred_log, 0.0, 12.0))

    return {
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "rmse_log": round(float(root_mean_squared_error(y_true_log, y_pred_log)), 4),
        "mae_log": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "rmse_usd": round(float(root_mean_squared_error(y_true_usd, y_pred_usd)), 2),
        "mae_usd": round(float(mean_absolute_error(y_true_usd, y_pred_usd)), 2),
        "mape_usd": round(float(mean_absolute_percentage_error(y_true_usd, y_pred_usd)), 4),
    }
