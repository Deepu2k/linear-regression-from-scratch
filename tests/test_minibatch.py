import numpy as np
import pytest

from linreg.model import (
    Standardizer,
    add_intercept,
    gradient_descent,
    minibatch_gradient_descent,
    mse,
    normal_equation,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(2)
    X = np.column_stack([rng.uniform(0.3, 15, 2000), rng.uniform(2, 60, 2000)])
    y = 2.5 + X @ [2.5, 0.3] + rng.normal(0, 1, 2000)
    Z1 = add_intercept(Standardizer().fit(X).transform(X))
    return Z1, y, normal_equation(Z1, y)


def test_one_batch_per_epoch_is_ordinary_gradient_descent(data):
    Z1, y, _ = data
    mb = minibatch_gradient_descent(Z1, y, learning_rate=0.1, batch_size=len(y), epochs=50)
    gd = gradient_descent(Z1, y, learning_rate=0.1, max_epochs=50, tolerance=0)
    np.testing.assert_allclose(mb.theta, gd.theta)  # shuffling the rows doesn't change a full-batch step
    assert mb.updates == 50


def test_minibatch_gets_close_to_the_exact_answer(data):
    Z1, y, best = data
    result = minibatch_gradient_descent(Z1, y, learning_rate=0.05, batch_size=32, epochs=20)
    np.testing.assert_allclose(result.theta, best, atol=0.1)
    assert result.updates == 20 * 63  # ceil(2000 / 32) steps per pass


def test_many_cheap_steps_beat_one_full_step_per_pass(data):
    Z1, y, best = data
    full = minibatch_gradient_descent(Z1, y, learning_rate=0.1, batch_size=len(y), epochs=2)
    small = minibatch_gradient_descent(Z1, y, learning_rate=0.05, batch_size=32, epochs=2)
    assert mse(Z1, y, small.theta) < mse(Z1, y, full.theta)


def test_decay_lets_stochastic_descent_settle(data):
    Z1, y, best = data
    flat = minibatch_gradient_descent(Z1, y, learning_rate=0.01, batch_size=1, epochs=15)
    decayed = minibatch_gradient_descent(Z1, y, learning_rate=0.01, batch_size=1, epochs=15, decay=0.5)
    best_loss = mse(Z1, y, best)
    assert mse(Z1, y, decayed.theta) - best_loss < mse(Z1, y, flat.theta) - best_loss


def test_reproducible_and_records_progress(data):
    Z1, y, _ = data
    a = minibatch_gradient_descent(Z1, y, epochs=3, seed=4)
    b = minibatch_gradient_descent(Z1, y, epochs=3, seed=4)
    np.testing.assert_array_equal(a.theta, b.theta)
    assert a.epochs_seen[0] == 0 and a.epochs_seen[-1] == 3
    assert len(a.losses) == len(a.epochs_seen) > 3 * 9


def test_bad_batch_size(data):
    Z1, y, _ = data
    with pytest.raises(ValueError):
        minibatch_gradient_descent(Z1, y, batch_size=0)
