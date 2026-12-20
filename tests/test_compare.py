import numpy as np

from linreg.compare import compare_with_sklearn
from linreg.model import fit


def test_my_fit_matches_sklearn():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(0, 20, 400), rng.uniform(0, 60, 400)])
    y = 2.5 + X @ [2.5, 0.3] + rng.normal(0, 1, 400)
    f = fit(X, y)
    c = compare_with_sklearn(X, y, f.theta_normal, f.theta_gd, X)
    assert c.max_coef_diff_normal < 1e-9  # same closed-form answer, up to rounding
    assert c.max_coef_diff_gd < 1e-4  # gradient descent stops a hair short of the exact optimum
    assert c.max_prediction_diff_gd < 1e-3  # a tenth of a cent
