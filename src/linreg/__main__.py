"""Run everything: python -m linreg [--input taxis.csv] [--out outputs]"""

import argparse
import json
from pathlib import Path

import numpy as np

from linreg.compare import compare_with_sklearn
from linreg.data import (
    FEATURES,
    FEATURES_WITH_JFK,
    ROOT,
    download,
    drop_impossible,
    feature_matrix,
    jfk_manhattan,
    load_trips,
    train_test_split,
)
from linreg.errors import suspicious, to_markdown, worst_errors
from linreg.learning import learning_curve
from linreg.metrics import summary
from linreg.model import (
    add_intercept,
    fit,
    gradient_descent,
    minibatch_gradient_descent,
    mse,
    normal_equation,
    predict,
    unscale,
)
from linreg.plots import learning_curve_plot, loss_curves, minibatch_curves, predicted_vs_actual, residuals
from linreg.rules import apply_flat_fare

LEARNING_RATE = 0.1
CURVE_SIZES = [3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
MB_EPOCHS = 30
# label, batch size (None = every trip), learning rate, decay
MB_CONFIGS = [
    ("full batch", None, 0.1, 0.0),
    ("mini-batch of 32", 32, 0.05, 0.0),
    ("stochastic (1 trip)", 1, 0.01, 0.0),
    ("stochastic, shrinking rate", 1, 0.01, 0.5),
]


def _coefs(theta: np.ndarray, names: list[str]) -> dict[str, float]:
    return {"intercept": round(float(theta[0]), 4)} | {
        n: round(float(t), 4) for n, t in zip(names, theta[1:], strict=True)
    }


def _round(d: dict) -> dict:
    return {k: round(v, 4) for k, v in d.items()}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="taxis CSV (default: download the pinned file)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args(argv)
    out = args.out
    (out / "plots").mkdir(parents=True, exist_ok=True)

    trips, dropped = drop_impossible(load_trips(args.input or download()))
    train, test = train_test_split(len(trips))
    y, flagged = trips.fare, suspicious(trips)
    X = feature_matrix(trips)
    print(f"{len(trips):,} trips ({dropped} zero-duration removed): {len(train):,} train, {len(test):,} test")

    # Model 1: every trip.
    f1 = fit(X[train], y[train], LEARNING_RATE)
    cmp1 = compare_with_sklearn(X[train], y[train], f1.theta_normal, f1.theta_gd, X[test])
    pred1 = predict(X[test], f1.theta_normal)
    clean_test = test[~flagged[test]]
    misses1 = worst_errors(trips, test, pred1, k=10)
    pred1_clean = predict(X[clean_test], f1.theta_normal)

    # Model 2: the same, trained without the records that can't be real rides.
    clean_train = train[~flagged[train]]
    f2 = fit(X[clean_train], y[clean_train], LEARNING_RATE)
    cmp2 = compare_with_sklearn(X[clean_train], y[clean_train], f2.theta_normal, f2.theta_gd, X[clean_test])
    pred2_clean = predict(X[clean_test], f2.theta_normal)
    misses2 = worst_errors(trips, clean_test, pred2_clean, k=10)
    resid2 = y[clean_test] - pred2_clean

    # Model 2 plus the flat-fare rule: $52 for trips between JFK and Manhattan.
    flat = jfk_manhattan(trips)
    pred_rule = apply_flat_fare(pred2_clean, flat[clean_test])
    resid_rule = y[clean_test] - pred_rule
    long_trips = trips.distance[clean_test] >= 15
    misses_rule = worst_errors(trips, clean_test, pred_rule, k=10)

    # Learning curve for the final model (line + flat-fare rule): how much data does it need?
    sizes = [n for n in CURVE_SIZES if n < len(clean_train)] + [len(clean_train)]
    curve = learning_curve(X, y, clean_train, clean_test, sizes, flat=flat)

    # Experiment: does a JFK flag fix the flat-fare misses?
    Xj = feature_matrix(trips, jfk=True)
    fj = fit(Xj[clean_train], y[clean_train], LEARNING_RATE)
    predj_clean = predict(Xj[clean_test], fj.theta_normal)

    # Loss curves on model 2's training data, standardized as gradient descent sees it.
    Z1 = add_intercept(f2.scaler.transform(X[clean_train]))
    best = mse(Z1, y[clean_train], normal_equation(Z1, y[clean_train]))
    limit = f2.max_learning_rate
    rates = [0.01, LEARNING_RATE, round(0.9 * limit, 2), round(1.05 * limit, 2)]
    runs = {lr: gradient_descent(Z1, y[clean_train], learning_rate=lr, max_epochs=5000) for lr in rates}

    # Mini-batch and stochastic gradient descent on the same standardized training data.
    mb_runs = {
        label: minibatch_gradient_descent(
            Z1,
            y[clean_train],
            learning_rate=lr,
            batch_size=bs or len(clean_train),
            epochs=MB_EPOCHS,
            decay=decay,
        )
        for label, bs, lr, decay in MB_CONFIGS
    }

    def mb_summary(label: str, bs: int | None, lr: float, decay: float) -> dict:
        run = mb_runs[label]
        theta = unscale(run.theta, f2.scaler)
        coef_gap = float(np.abs(theta - f2.theta_normal).max())
        test_rmse = summary(y[clean_test], predict(X[clean_test], theta))["rmse"]
        one_pass = run.losses[run.epochs_seen.index(1.0)]
        return {
            "batch_size": bs or len(clean_train),
            "learning_rate": lr,
            "decay": decay,
            "steps": run.updates,
            "excess_loss_after_1_pass": round(one_pass - best, 4),
            "excess_loss_after_all_passes": round(run.losses[-1] - best, 4),
            "coefficients": _coefs(theta, FEATURES),
            "max_coefficient_difference_vs_normal_equation": round(coef_gap, 4),
            "test_rmse_without_suspicious": round(test_rmse, 4),
        }

    results = {
        "trips": len(trips),
        "removed_zero_duration": dropped,
        "train": len(train),
        "test": len(test),
        "suspicious_records": int(flagged.sum()),
        "model_all_trips": {
            "coefficients_normal_equation": _coefs(f1.theta_normal, FEATURES),
            "coefficients_gradient_descent": _coefs(f1.theta_gd, FEATURES),
            "gradient_descent_steps": f1.gd.epochs,
            "sklearn_max_coefficient_difference": {
                "normal_equation": cmp1.max_coef_diff_normal,
                "gradient_descent": cmp1.max_coef_diff_gd,
            },
            "test_all_trips": _round(summary(y[test], pred1)),
            "test_without_suspicious": _round(summary(y[clean_test], pred1_clean)),
        },
        "model_without_suspicious": {
            "coefficients_normal_equation": _coefs(f2.theta_normal, FEATURES),
            "gradient_descent_steps": f2.gd.epochs,
            "sklearn_max_coefficient_difference": {
                "normal_equation": cmp2.max_coef_diff_normal,
                "gradient_descent": cmp2.max_coef_diff_gd,
            },
            "test_without_suspicious": _round(summary(y[clean_test], pred2_clean)),
            "test_all_trips": _round(summary(y[test], predict(X[test], f2.theta_normal))),
            "mean_residual_15_miles_plus": round(float(resid2[trips.distance[clean_test] >= 15].mean()), 2),
        },
        "model_with_flat_fare_rule": {
            "jfk_manhattan_trips": int(flat.sum()),
            "share_charged_exactly_52": round(float(np.mean(y[flat] == 52.0)), 4) if flat.any() else None,
            "test_trips_changed": int(flat[clean_test].sum()),
            "test_without_suspicious": _round(summary(y[clean_test], pred_rule)),
            "mean_residual_15_miles_plus": round(float(resid_rule[long_trips].mean()), 2),
        },
        "learning_curve": [p.as_dict() for p in curve],
        "minibatch": {
            "passes": MB_EPOCHS,
            "runs": {label: mb_summary(label, bs, lr, decay) for label, bs, lr, decay in MB_CONFIGS},
        },
        "experiment_jfk_flag": {
            "coefficients": _coefs(fj.theta_normal, FEATURES_WITH_JFK),
            "test_without_suspicious": _round(summary(y[clean_test], predj_clean)),
        },
        "learning_rates": {
            "max_stable": round(limit, 4),
            "runs": {
                str(lr): {"steps": r.epochs, "converged": r.converged, "diverged": r.diverged}
                for lr, r in runs.items()
            },
        },
    }  # fmt: skip
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "worst_errors.md").write_text(
        "# Worst test-set errors\n\n## Model trained on every trip\n\n"
        + to_markdown(misses1)
        + "\n\n## Model trained without the 0-mile and under-a-minute records (evaluated on real rides)\n\n"
        + to_markdown(misses2)
        + "\n\n## Same model plus the JFK-Manhattan flat-fare rule (evaluated on real rides)\n\n"
        + to_markdown(misses_rule)
        + "\n"
    )
    loss_curves(runs, best, limit, out / "plots" / "loss_curve.png")
    predicted_vs_actual(
        y[test], pred1, flagged[test], out / "plots" / "predicted_vs_actual.png", "Predicted vs actual fare"
    )
    residuals(trips.distance[clean_test], resid2, out / "plots" / "residuals.png")
    learning_curve_plot(curve, out / "plots" / "learning_curve.png")
    minibatch_curves(mb_runs, best, out / "plots" / "minibatch.png")

    m1, m2 = results["model_all_trips"], results["model_without_suspicious"]
    b, per_mile, per_min = f2.theta_normal
    print(f"fare ≈ ${b:.2f} + ${per_mile:.2f}/mile + ${per_min:.2f}/minute")
    print(f"test RMSE: ${m1['test_all_trips']['rmse']:.2f} on every trip, "
          f"${m2['test_without_suspicious']['rmse']:.2f} on real rides")  # fmt: skip
    rule_rmse = results["model_with_flat_fare_rule"]["test_without_suspicious"]["rmse"]
    print(f"with the JFK flat-fare rule: ${rule_rmse:.2f} on real rides")
    print(f"wrote results.json, worst_errors.md and 5 plots to {out}")
    return results


if __name__ == "__main__":
    main()
