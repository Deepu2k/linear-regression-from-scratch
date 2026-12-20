"""Checking my answer against scikit-learn. scikit-learn is never used to fit the model itself."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Comparison:
    sklearn_theta: np.ndarray  # intercept first, like mine
    max_coef_diff_normal: float
    max_coef_diff_gd: float
    max_prediction_diff_normal: float  # in dollars, over the rows given
    max_prediction_diff_gd: float


def compare_with_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    theta_normal: np.ndarray,
    theta_gd: np.ndarray,
    X_eval: np.ndarray,
) -> Comparison:
    from sklearn.linear_model import LinearRegression  # dev dependency, imported only here

    model = LinearRegression().fit(X_train, y_train)
    sk = np.concatenate([[model.intercept_], model.coef_])
    sk_pred = model.predict(X_eval)

    def pred(theta: np.ndarray) -> np.ndarray:
        return theta[0] + X_eval @ theta[1:]

    return Comparison(
        sklearn_theta=sk,
        max_coef_diff_normal=float(np.abs(theta_normal - sk).max()),
        max_coef_diff_gd=float(np.abs(theta_gd - sk).max()),
        max_prediction_diff_normal=float(np.abs(pred(theta_normal) - sk_pred).max()),
        max_prediction_diff_gd=float(np.abs(pred(theta_gd) - sk_pred).max()),
    )
