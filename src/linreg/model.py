"""Linear regression two ways, with nothing but NumPy.

The model: y ≈ X @ w + b. With a column of ones added to X, that is y ≈ X1 @ theta.
The loss: mean squared error, MSE = mean((X1 @ theta - y) ** 2).

1. Normal equation. Setting the gradient of the MSE to zero gives (X1ᵀ X1) theta = X1ᵀ y, which can
   be solved directly. I use np.linalg.solve rather than inverting X1ᵀ X1: it is faster and more
   accurate, and never forms the inverse.
2. Gradient descent. Start at theta = 0 and repeatedly step downhill:
   theta <- theta - learning_rate * gradient, where gradient = (2/n) X1ᵀ (X1 @ theta - y).
   Features are standardized first (mean 0, standard deviation 1). Otherwise distance in miles and
   duration in minutes would sit on very different scales and one learning rate could not suit both.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Standardizer:
    """Learns each column's mean and standard deviation from the training data only."""

    mean: np.ndarray = field(default_factory=lambda: np.array([]))
    std: np.ndarray = field(default_factory=lambda: np.array([]))

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0  # a constant column stays constant instead of dividing by 0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def add_intercept(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X])


def mse(X1: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    return float(np.mean((X1 @ theta - y) ** 2))


def gradient(X1: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return (2 / len(y)) * X1.T @ (X1 @ theta - y)


def normal_equation(X1: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (X1ᵀ X1) theta = X1ᵀ y.

    If a feature never changes (say, a JFK flag in a sample with no JFK trips), X1ᵀ X1 is singular
    and has no unique solution. Then least squares picks the smallest-norm theta that fits best.
    """
    try:
        return np.linalg.solve(X1.T @ X1, X1.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(X1, y, rcond=None)[0]


@dataclass
class GDResult:
    theta: np.ndarray
    losses: list[float]  # training MSE before each step, then after the last one
    converged: bool
    diverged: bool

    @property
    def epochs(self) -> int:
        return len(self.losses) - 1


def gradient_descent(
    X1: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    max_epochs: int = 10_000,
    tolerance: float = 1e-12,
) -> GDResult:
    """Full-batch gradient descent on the MSE.

    Stops when the loss improves by less than `tolerance` (relative), or when it blows up: a
    learning rate that is too large makes each step overshoot further than the last.
    """
    theta = np.zeros(X1.shape[1])
    losses = [mse(X1, y, theta)]
    for _ in range(max_epochs):
        theta = theta - learning_rate * gradient(X1, y, theta)
        loss = mse(X1, y, theta)
        losses.append(loss)
        if not np.isfinite(loss) or loss > 1e6 * losses[0]:
            return GDResult(theta, losses, converged=False, diverged=True)
        if abs(losses[-2] - loss) <= tolerance * max(losses[-2], 1e-300):
            return GDResult(theta, losses, converged=True, diverged=False)
    return GDResult(theta, losses, converged=False, diverged=False)


def max_stable_learning_rate(X1: np.ndarray) -> float:
    """Gradient descent on MSE settles only if learning_rate < 1 / λmax, where λmax is the largest
    eigenvalue of (1/n) X1ᵀ X1. Above that, every step overshoots and the loss grows."""
    return 1.0 / float(np.linalg.eigvalsh(X1.T @ X1 / len(X1)).max())


def unscale(theta_std: np.ndarray, scaler: Standardizer) -> np.ndarray:
    """Turn coefficients learned on standardized features back into real units.

    If z = (x - mean) / std, then w_z * z = (w_z / std) * x - w_z * mean / std. So each slope is
    divided by its column's std, and the intercept absorbs the shifts.
    """
    slopes = theta_std[1:] / scaler.std
    intercept = theta_std[0] - np.sum(slopes * scaler.mean)
    return np.concatenate([[intercept], slopes])


def predict(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Predict with coefficients in real units: theta[0] is the intercept."""
    return add_intercept(X) @ theta


@dataclass
class Fit:
    """Both methods fitted on the same training data. Coefficients are in real units."""

    theta_normal: np.ndarray
    theta_gd: np.ndarray
    gd: GDResult
    scaler: Standardizer
    max_learning_rate: float


def fit(X_train: np.ndarray, y_train: np.ndarray, learning_rate: float = 0.1) -> Fit:
    scaler = Standardizer().fit(X_train)
    Z1 = add_intercept(scaler.transform(X_train))
    gd = gradient_descent(Z1, y_train, learning_rate=learning_rate)
    return Fit(
        theta_normal=unscale(normal_equation(Z1, y_train), scaler),
        theta_gd=unscale(gd.theta, scaler),
        gd=gd,
        scaler=scaler,
        max_learning_rate=max_stable_learning_rate(Z1),
    )
