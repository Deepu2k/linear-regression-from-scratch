"""The whole pipeline on a small synthetic file shaped like the real one."""

import csv
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from linreg.__main__ import main

HEADER = [
    "pickup", "dropoff", "passengers", "distance", "fare", "tip", "tolls", "total", "color", "payment",
    "pickup_zone", "dropoff_zone", "pickup_borough", "dropoff_borough",
]  # fmt: skip


@pytest.fixture
def trips_csv(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "taxis.csv"
    start = datetime(2019, 3, 1, 8)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i in range(300):
            miles = round(float(rng.uniform(0.3, 15)), 2)
            minutes = float(miles * 3 + rng.uniform(1, 10))
            fare = round(2.5 + 2.5 * miles + 0.3 * minutes + float(rng.normal(0, 0.5)), 2)
            if i % 50 == 0:  # a few broken records: 0 miles, big fare
                miles, fare = 0.0, 52.0
            if i == 7:  # one trip that ends when it starts
                minutes = 0
            t0 = start + timedelta(minutes=37 * i)
            t1 = t0 + timedelta(minutes=minutes)
            w.writerow([t0, t1, 1, miles, fare, 0, 0, fare, "yellow", "cash", "Midtown East", "Clinton East",
                        "Manhattan", "Manhattan"])  # fmt: skip
    return path


def test_full_run(trips_csv, tmp_path):
    out = tmp_path / "out"
    results = main(["--input", str(trips_csv), "--out", str(out)])
    assert results["removed_zero_duration"] == 1
    assert results["suspicious_records"] == 6
    clean = results["model_without_suspicious"]
    assert clean["coefficients_normal_equation"]["distance (miles)"] == pytest.approx(2.5, abs=0.15)
    assert clean["test_without_suspicious"]["r2"] > 0.98
    assert results["model_all_trips"]["sklearn_max_coefficient_difference"]["normal_equation"] < 1e-8
    assert results["learning_rates"]["runs"][str(max(map(float, results["learning_rates"]["runs"])))][
        "diverged"
    ]
    rule = results["model_with_flat_fare_rule"]
    assert (
        rule["jfk_manhattan_trips"] == 0
    )  # the synthetic trips never go to JFK, so the rule changes nothing
    assert rule["test_without_suspicious"] == clean["test_without_suspicious"]
    assert json.loads((out / "results.json").read_text()) == results
    assert (out / "worst_errors.md").read_text().count("0 miles recorded") >= 1
    mb = results["minibatch"]["runs"]
    assert mb["full batch"]["steps"] == 30
    assert (
        mb["mini-batch of 32"]["excess_loss_after_all_passes"]
        < mb["full batch"]["excess_loss_after_all_passes"]
    )
    curve = results["learning_curve"]
    assert curve[0]["n"] == 3 and curve[0]["train_mae"] == 0
    assert curve[-1]["n"] == results["train"] - 5  # every clean training trip (5 broken ones left out)
    assert sorted(p.name for p in (out / "plots").iterdir()) == [
        "learning_curve.png",
        "loss_curve.png",
        "minibatch.png",
        "predicted_vs_actual.png",
        "residuals.png",
    ]
