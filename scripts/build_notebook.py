"""Write notebooks/walkthrough.ipynb from the cells below, then execute it in place.

python scripts/build_notebook.py
"""

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(
        "# Linear regression from scratch: predicting NYC taxi fares\n\n"
        "6,427 real taxi trips from March 2019. The question: how well can a straight-line model predict "
        "the fare from the distance and the trip time? The model is fitted two ways with NumPy only "
        "(the normal equation and gradient descent), then checked against scikit-learn."
    ),
    code(
        "import sys\n"
        "from pathlib import Path\n\n"
        "import numpy as np\n"
        "from IPython.display import Image, Markdown, display\n\n"
        "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'pyproject.toml').exists())\n"
        "sys.path.insert(0, str(ROOT / 'src'))\n\n"
        "from linreg.compare import compare_with_sklearn\n"
        "from linreg.data import download, drop_impossible, feature_matrix, load_trips, train_test_split\n"
        "from linreg.errors import suspicious, to_markdown, worst_errors\n"
        "from linreg.metrics import summary\n"
        "from linreg.model import add_intercept, fit, gradient_descent, mse, normal_equation, predict\n"
        "from linreg import plots\n\n"
        "trips, dropped = drop_impossible(load_trips(download()))\n"
        "X, y = feature_matrix(trips), trips.fare\n"
        "train, test = train_test_split(len(trips))\n"
        "print(f'{len(trips):,} trips ({dropped} that lasted 0 seconds removed), '\n"
        "      f'{len(train):,} for training, {len(test):,} held back for testing')"
    ),
    md("## 1. Fit it two ways"),
    code(
        "f = fit(X[train], y[train], learning_rate=0.1)\n"
        "for name, theta in [('normal equation', f.theta_normal), ('gradient descent', f.theta_gd)]:\n"
        "    print(f'{name:17} fare = ${theta[0]:.4f} + ${theta[1]:.4f}/mile + ${theta[2]:.4f}/minute')\n"
        "print(f'gradient descent took {f.gd.epochs} steps')"
    ),
    md(
        "Both land on the same line. In 2019 the NYC meter charged $2.50 to start, $2.50 a mile and "
        "50 cents a minute in slow traffic, so the fitted prices are in the right neighbourhood."
    ),
    md("## 2. Check against scikit-learn"),
    code(
        "c = compare_with_sklearn(X[train], y[train], f.theta_normal, f.theta_gd, X[test])\n"
        "print('scikit-learn:', np.round(c.sklearn_theta, 4))\n"
        "print(f'largest coefficient difference: normal equation {c.max_coef_diff_normal:.1e}, '\n"
        "      f'gradient descent {c.max_coef_diff_gd:.1e}')\n"
        "print(f'largest prediction difference on the test set: ${c.max_prediction_diff_gd:.6f}')"
    ),
    md("## 3. The loss curve"),
    code(
        "Z1 = add_intercept(f.scaler.transform(X[train]))\n"
        "best = mse(Z1, y[train], normal_equation(Z1, y[train]))\n"
        "limit = f.max_learning_rate\n"
        "rates = [0.01, 0.1, round(0.9 * limit, 2), round(1.05 * limit, 2)]\n"
        "runs = {lr: gradient_descent(Z1, y[train], learning_rate=lr, max_epochs=5000) for lr in rates}\n"
        "path = plots.loss_curves(runs, best, limit, ROOT / 'outputs' / 'plots' / 'loss_curve.png')\n"
        "display(Image(filename=str(path), width=720))"
    ),
    md(
        "The y axis shows how far the training loss still is from the best possible value. A steady "
        "straight drop on this log scale means each step closes the same fraction of the gap. Small "
        "learning rates are safe but slow. Just above the limit of "
        "1/λmax, every step overshoots and the loss explodes."
    ),
    md("## 3b. Mini-batch and stochastic gradient descent"),
    code(
        "from linreg.model import minibatch_gradient_descent, unscale\n\n"
        "configs = [('full batch', len(train), 0.1, 0.0), ('mini-batch of 32', 32, 0.05, 0.0),\n"
        "           ('stochastic (1 trip)', 1, 0.01, 0.0), ('stochastic, shrinking rate', 1, 0.01, 0.5)]\n"
        "mb_runs = {}\n"
        "for label, bs, lr, decay in configs:\n"
        "    run = minibatch_gradient_descent(Z1, y[train], learning_rate=lr, batch_size=bs,\n"
        "                                     epochs=30, decay=decay)\n"
        "    mb_runs[label] = run\n"
        "    b0, b1, b2 = unscale(run.theta, f.scaler)\n"
        "    print(f'{label:27} {run.updates:7,} steps  '\n"
        "          f'fare = ${b0:.2f} + ${b1:.2f}/mile + ${b2:.3f}/minute')\n"
        "path = plots.minibatch_curves(mb_runs, best, ROOT / 'outputs' / 'plots' / 'minibatch.png')\n"
        "display(Image(filename=str(path), width=820))"
    ),
    md(
        "Mini-batches take many cheap steps per pass, so they reach the answer long before full batch "
        "does, but they keep wobbling around it. One trip per step wobbles most, unless the learning "
        "rate shrinks over time.\n\n"
        "This runs on every trip, broken records included, and each $80-for-0-miles row jolts the small "
        "batches when it comes up. That's why mini-batch lands further from the exact answer here than "
        "in RESULTS.md, which uses real rides only."
    ),
    md("## 4. Predicted vs actual"),
    code(
        "flagged = suspicious(trips)\n"
        "pred = predict(X[test], f.theta_normal)\n"
        "print('test set:', {k: round(v, 3) for k, v in summary(y[test], pred).items()})\n"
        "path = plots.predicted_vs_actual(y[test], pred, flagged[test],\n"
        "                                 ROOT / 'outputs' / 'plots' / 'predicted_vs_actual.png',\n"
        "                                 'Predicted vs actual fare')\n"
        "display(Image(filename=str(path), width=560))"
    ),
    md("## 5. The worst errors"),
    code("display(Markdown(to_markdown(worst_errors(trips, test, pred, k=10))))"),
    md(
        "The biggest misses are not the model's fault. They are records that cannot be real metered rides: "
        "$52 or $80 for 0 miles in under a minute. A few rows like that are why RMSE is about four times MAE."
    ),
    md("## 6. Without the broken records"),
    code(
        "clean_train, clean_test = train[~flagged[train]], test[~flagged[test]]\n"
        "print(f'{flagged.sum()} trips have 0 miles or last under a minute')\n"
        "f2 = fit(X[clean_train], y[clean_train])\n"
        "pred2 = predict(X[clean_test], f2.theta_normal)\n"
        "b, per_mile, per_min = f2.theta_normal\n"
        "print(f'fare = ${b:.2f} + ${per_mile:.2f}/mile + ${per_min:.2f}/minute')\n"
        "scores = summary(y[clean_test], pred2)\n"
        "print('real rides in the test set:', {k: round(v, 3) for k, v in scores.items()})"
    ),
    md("## 7. Residuals"),
    code(
        "res = y[clean_test] - pred2\n"
        "out = ROOT / 'outputs' / 'plots' / 'residuals.png'\n"
        "path = plots.residuals(trips.distance[clean_test], res, out)\n"
        "display(Image(filename=str(path), width=820))\n"
        "for lo, hi in [(0, 3), (3, 8), (8, 15), (15, 40)]:\n"
        "    m = (trips.distance[clean_test] >= lo) & (trips.distance[clean_test] < hi)\n"
        "    print(f'{lo:>2}-{hi:<2} miles: {m.sum():4} trips, average miss {res[m].mean():+.2f}, '\n"
        "          f'typical size {np.abs(res[m]).mean():.2f}')"
    ),
    md(
        "Short trips are predicted almost perfectly. Long trips are overpredicted on average, and the "
        "misses get bigger. Many long trips go to JFK, which has a $52 flat fare."
    ),
    md("## 8. Does a JFK flag fix it?"),
    code(
        "Xj = feature_matrix(trips, jfk=True)\n"
        "fj = fit(Xj[clean_train], y[clean_train])\n"
        "print('coefficients:', np.round(fj.theta_normal, 3))\n"
        "scores = summary(y[clean_test], predict(Xj[clean_test], fj.theta_normal))\n"
        "print('real rides in the test set:', {k: round(v, 3) for k, v in scores.items()})"
    ),
    md(
        "Hardly. A flag can only add a fixed amount on top of the per-mile price, but a flat fare replaces "
        "the meter: $52 for 15 miles or for 28. A straight line can't express \"ignore distance for these "
        'trips". That would take a separate rule or a different kind of model.'
    ),
    md("## 9. A rule instead of a feature"),
    code(
        "from linreg.data import jfk_manhattan\n"
        "from linreg.rules import apply_flat_fare\n\n"
        "flat = jfk_manhattan(trips)\n"
        "print(f'{flat.sum()} trips between JFK and Manhattan; share charged exactly $52: '\n"
        "      f'{np.mean(y[flat] == 52):.0%}')\n"
        "with_rule = apply_flat_fare(pred2, flat[clean_test])\n"
        "scores = summary(y[clean_test], with_rule)\n"
        "print('real rides in the test set, with the rule:', {k: round(v, 3) for k, v in scores.items()})\n"
        "long = trips.distance[clean_test] >= 15\n"
        "print(f'average miss on 15+ mile trips: {res[long].mean():+.2f} before, '\n"
        "      f'{(y[clean_test] - with_rule)[long].mean():+.2f} with the rule')"
    ),
    md(
        "Every JFK–Manhattan trip cost exactly $52, so the rule is exact. It changes only a few test "
        "trips, but they were among the worst misses."
    ),
    md("## 10. How much data does it need?"),
    code(
        "from linreg.learning import learning_curve\n\n"
        "sizes = [3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, len(clean_train)]\n"
        "curve = learning_curve(X, y, clean_train, clean_test, sizes, flat=flat)\n"
        "for p in curve:\n"
        "    print(f'{p.n:5,} trips: training MAE ${p.train_mae:.2f}, test MAE ${p.test_mae:.2f} '\n"
        "          f'(test, 10th-90th percentile: ${p.test_mae_p10:.2f}-${p.test_mae_p90:.2f})')\n"
        "path = plots.learning_curve_plot(curve, ROOT / 'outputs' / 'plots' / 'learning_curve.png')\n"
        "display(Image(filename=str(path), width=720))"
    ),
    md(
        "Three trips get memorized (zero training error, large test error). By 50 to 100 trips the "
        "curves meet, and after that more data barely helps: the straight line has learned all it can.\n\n"
        "What the loss curve and residuals are telling me, in plain words: [RESULTS.md](../RESULTS.md)."
    ),
]

nb = nbf.v4.new_notebook(
    cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}}
)
out = ROOT / "notebooks" / "walkthrough.ipynb"
nbf.write(nb, out)
subprocess.run(
    [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(out)],
    check=True,
    cwd=out.parent,
)
print(f"wrote and executed {out.relative_to(ROOT)}")
