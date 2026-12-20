import numpy as np
import pytest

from linreg.metrics import mae, r2, rmse
from linreg.model import (
    Standardizer,
    add_intercept,
    gradient,
    gradient_descent,
    max_stable_learning_rate,
    mse,
    normal_equation,
    predict,
    unscale,
)

TRUE = np.array([2.5, 3.0, -0.5])  # intercept, then two slopes


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0, 20, 500), rng.uniform(0, 60, 500)])  # miles-like, minutes-like
    y = TRUE[0] + X @ TRUE[1:] + rng.normal(0, 0.1, 500)
    return X, y


def test_normal_equation_recovers_known_coefficients(data):
    X, y = data
    np.testing.assert_allclose(normal_equation(add_intercept(X), y), TRUE, atol=0.03)


def test_exact_fit_without_noise():
    X = np.array([[1.0], [2.0], [3.0]])
    y = 1 + 2 * X[:, 0]
    np.testing.assert_allclose(normal_equation(add_intercept(X), y), [1, 2])


def test_gradient_matches_finite_differences(data):
    X, y = data
    X1, theta, eps = add_intercept(X), np.array([0.3, -0.2, 0.1]), 1e-6
    numeric = [(mse(X1, y, theta + eps * e) - mse(X1, y, theta - eps * e)) / (2 * eps) for e in np.eye(3)]
    np.testing.assert_allclose(gradient(X1, y, theta), numeric, rtol=1e-5)


def test_gradient_descent_matches_normal_equation(data):
    X, y = data
    scaler = Standardizer().fit(X)
    Z1 = add_intercept(scaler.transform(X))
    result = gradient_descent(Z1, y, learning_rate=0.1)
    assert result.converged and not result.diverged
    np.testing.assert_allclose(result.theta, normal_equation(Z1, y), rtol=1e-6)
    np.testing.assert_allclose(unscale(result.theta, scaler), TRUE, atol=0.03)


def test_loss_never_increases_with_a_stable_learning_rate(data):
    X, y = data
    Z1 = add_intercept(Standardizer().fit(X).transform(X))
    losses = gradient_descent(Z1, y, learning_rate=0.1).losses
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:], strict=False))


def test_too_large_learning_rate_diverges(data):
    X, y = data
    Z1 = add_intercept(Standardizer().fit(X).transform(X))
    limit = max_stable_learning_rate(Z1)
    assert gradient_descent(Z1, y, learning_rate=1.1 * limit).diverged
    assert gradient_descent(Z1, y, learning_rate=0.9 * limit).converged


def test_unscaled_coefficients_give_same_predictions(data):
    X, y = data
    scaler = Standardizer().fit(X)
    theta_std = normal_equation(add_intercept(scaler.transform(X)), y)
    np.testing.assert_allclose(
        predict(X, unscale(theta_std, scaler)), add_intercept(scaler.transform(X)) @ theta_std
    )


def test_standardizer_uses_training_statistics():
    train, test = np.array([[0.0], [10.0]]), np.array([[20.0]])
    scaler = Standardizer().fit(train)
    assert scaler.transform(test)[0, 0] == pytest.approx(3.0)  # (20 - 5) / 5


def test_constant_column_does_not_divide_by_zero():
    Z = Standardizer().fit(np.array([[1.0, 5.0], [2.0, 5.0]])).transform(np.array([[1.5, 5.0]]))
    assert np.all(np.isfinite(Z))


def test_metrics():
    y, pred = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])
    assert mae(y, pred) == pytest.approx(2 / 3)
    assert rmse(y, pred) == pytest.approx(np.sqrt(4 / 3))
    assert r2(y, y) == 1.0
    assert r2(y, np.full(3, 2.0)) == 0.0


def test_normal_equation_survives_a_constant_feature():
    X = np.column_stack([np.arange(10.0), np.zeros(10)])  # second feature never changes
    y = 1 + 2 * X[:, 0]
    theta = normal_equation(add_intercept(X), y)
    np.testing.assert_allclose(add_intercept(X) @ theta, y, atol=1e-9)
    assert theta[2] == pytest.approx(0, abs=1e-9)
