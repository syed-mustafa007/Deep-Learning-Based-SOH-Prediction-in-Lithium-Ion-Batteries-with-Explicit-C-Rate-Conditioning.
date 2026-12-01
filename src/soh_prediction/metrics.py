"""Regression metrics for normalized SOH predictions."""

from __future__ import annotations

import numpy as np


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%) and coefficient of determination."""
    y_true = np.asarray(actual, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("actual and predicted must be non-empty arrays with equal shapes")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("actual and predicted values must be finite")

    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    mae = float(np.mean(np.abs(errors)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    total_variation = float(np.sum(np.square(y_true - np.mean(y_true))))
    r2 = 0.0 if total_variation <= 1e-12 else float(
        1.0 - np.sum(np.square(errors)) / total_variation
    )
    return {"RMSE": rmse, "MAE": mae, "MAPE_percent": mape, "R2": r2}
