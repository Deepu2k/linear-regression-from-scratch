import numpy as np
import pytest

from linreg.learning import learning_curve


@pytest.fixture
def data():
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.uniform(0.3, 15, 1000), rng.uniform(2, 60, 1000)])
    y = 2.5 + X @ [2.5, 0.3] + rng.normal(0, 1, 1000)
    return X, y, np.arange(800), np.arange(800, 1000)


def test_three_trips_are_memorized(data):
    X, y, train, test = data
    (point,) = learning_curve(X, y, train, test, [3])
    assert point.train_mae == pytest.approx(0, abs=1e-8)  # 3 numbers fit 3 points exactly
    assert point.test_mae > 0.5


def test_curves_meet_with_more_data(data):
    X, y, train, test = data
    small, large = learning_curve(X, y, train, test, [5, 800])
    assert small.test_mae > large.test_mae
    assert large.train_mae == pytest.approx(large.test_mae, rel=0.15)  # noise sets the floor for both
    assert large.test_mae_p10 == large.test_mae_p90  # all rows: one possible draw


def test_reproducible(data):
    X, y, train, test = data
    assert learning_curve(X, y, train, test, [10], seed=1) == learning_curve(X, y, train, test, [10], seed=1)


def test_flat_fare_rule_is_applied(data):
    X, y, train, test = data
    y = y.copy()
    flat = np.zeros(len(y), dtype=bool)
    flat[test[:20]] = True
    y[flat] = 52.0
    with_rule = learning_curve(X, y, train, test, [800], flat=flat)[0]
    without = learning_curve(X, y, train, test, [800])[0]
    assert with_rule.test_mae < without.test_mae


def test_bad_size_rejected(data):
    X, y, train, test = data
    with pytest.raises(ValueError):
        learning_curve(X, y, train, test, [801])
