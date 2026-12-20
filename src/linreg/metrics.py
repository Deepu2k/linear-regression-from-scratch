"""How good are the predictions? All in dollars except R²."""

import numpy as np


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    """Root mean squared error: a typical miss, with big misses weighted more."""
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute error: the average miss."""
    return float(np.mean(np.abs(y - pred)))


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    """Share of the variation in y the model explains. 1 is perfect; 0 is no better than the mean."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def summary(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(y, pred), "mae": mae(y, pred), "r2": r2(y, pred)}
