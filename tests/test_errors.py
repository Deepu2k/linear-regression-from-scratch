from pathlib import Path

import numpy as np

from linreg.data import load_trips
from linreg.errors import explain, suspicious, to_markdown, worst_errors

SAMPLE = Path(__file__).parent / "fixtures" / "trips_sample.csv"


def test_suspicious_rows():
    trips = load_trips(SAMPLE)
    # row 3 lasted 0 minutes and went 0 miles; row 4 went 0 miles
    assert suspicious(trips).tolist() == [False, False, False, True, True]


def test_explain_reasons():
    assert explain(0.0, 11, 52.0, "Midtown East", "JFK Airport", 49).startswith("0 miles")
    assert explain(0.8, 0.1, 66.0, "JFK Airport", "JFK Airport", 60).startswith("trip lasted 6 seconds")
    assert explain(28.3, 52, 52.0, "World Trade Center", "JFK Airport", -25).startswith("JFK flat fare")
    assert "less than" in explain(5.9, 12, 10.0, "East Harlem", "LaGuardia Airport", -8)
    assert "more than" in explain(5.9, 12, 35.0, "East Harlem", "LaGuardia Airport", 16)


def test_worst_errors_sorted_by_size():
    trips = load_trips(SAMPLE)
    rows = np.arange(len(trips))
    predicted = trips.fare + np.array([1.0, -3.0, 0.5, 2.0, -40.0])
    misses = worst_errors(trips, rows, predicted, k=3)
    assert [m.row for m in misses] == [4, 1, 3]
    assert misses[0].residual == 40.0  # actual - predicted
    assert misses[0].reason.startswith("0 miles")
    table = to_markdown(misses)
    assert table.count("\n") == 4 and "+40.00" in table
