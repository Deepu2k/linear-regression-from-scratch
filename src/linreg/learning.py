"""Learning curve: fit on more and more trips and watch training and test error.

For each training-set size, draw that many trips at random from the training set, fit the line
(normal equation), and measure the typical miss on those same trips and on the full test set.
Repeat with different random draws and report the median, so one lucky or unlucky draw doesn't
decide the picture.

How to read it:
  * training error far below test error -> the model memorizes its few examples (overfitting)
  * both curves flat and close together -> more data won't help; a better model would
"""

from dataclasses import asdict, dataclass

import numpy as np

from linreg.metrics import mae, rmse
from linreg.model import add_intercept, normal_equation, predict
from linreg.rules import apply_flat_fare


@dataclass
class CurvePoint:
    n: int
    train_mae: float  # medians over the repeats
    test_mae: float
    test_mae_p10: float  # spread of test error across random draws
    test_mae_p90: float
    train_rmse: float
    test_rmse: float

    def as_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


def learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
    sizes: list[int],
    *,
    repeats: int = 30,
    seed: int = 0,
    flat: np.ndarray | None = None,
) -> list[CurvePoint]:
    """`flat` marks flat-fare trips: if given, they get the flat fare instead of the line, as in the
    final model."""
    rng = np.random.default_rng(seed)
    flat = np.zeros(len(y), dtype=bool) if flat is None else flat

    def predict_rows(theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return apply_flat_fare(predict(X[rows], theta), flat[rows])

    points = []
    for n in sizes:
        if not 1 <= n <= len(train_rows):
            raise ValueError(f"size {n} is outside 1..{len(train_rows)}")
        tr_mae, te_mae, tr_rmse, te_rmse = [], [], [], []
        for _ in range(repeats if n < len(train_rows) else 1):  # all rows: every draw is the same
            rows = rng.choice(train_rows, size=n, replace=False)
            theta = normal_equation(add_intercept(X[rows]), y[rows])
            tr_pred, te_pred = predict_rows(theta, rows), predict_rows(theta, test_rows)
            tr_mae.append(mae(y[rows], tr_pred))
            te_mae.append(mae(y[test_rows], te_pred))
            tr_rmse.append(rmse(y[rows], tr_pred))
            te_rmse.append(rmse(y[test_rows], te_pred))
        points.append(
            CurvePoint(
                n=n,
                train_mae=float(np.median(tr_mae)),
                test_mae=float(np.median(te_mae)),
                test_mae_p10=float(np.percentile(te_mae, 10)),
                test_mae_p90=float(np.percentile(te_mae, 90)),
                train_rmse=float(np.median(tr_rmse)),
                test_rmse=float(np.median(te_rmse)),
            )
        )
    return points
