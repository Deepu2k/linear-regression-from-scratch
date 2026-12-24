from pathlib import Path

import numpy as np
import pytest

from linreg.data import (
    drop_impossible,
    feature_matrix,
    is_jfk_trip,
    jfk_manhattan,
    load_trips,
    train_test_split,
)

SAMPLE = Path(__file__).parent / "fixtures" / "trips_sample.csv"


@pytest.fixture
def trips():
    return load_trips(SAMPLE)


def test_load(trips):
    assert len(trips) == 5
    assert trips.distance[0] == 1.6
    assert trips.fare[2] == 52.0


def test_duration_in_minutes(trips):
    assert trips.duration[0] == pytest.approx(6.25)  # 20:21:09 -> 20:27:24
    assert trips.duration[2] == pytest.approx(45.5)
    assert trips.duration[3] == 0


def test_drop_impossible_keeps_zero_distance(trips):
    kept, dropped = drop_impossible(trips)
    assert (len(kept), dropped) == (4, 1)
    assert 0.0 in kept.distance  # the zero-distance JFK trip with 11 minutes stays


def test_feature_matrix(trips):
    X = feature_matrix(trips)
    assert X.shape == (5, 2)
    np.testing.assert_allclose(X[0], [1.6, 6.25])
    Xj = feature_matrix(trips, jfk=True)
    assert Xj.shape == (5, 3)
    assert Xj[:, 2].tolist() == [0, 0, 1, 0, 1]


def test_is_jfk_trip():
    assert is_jfk_trip("JFK Airport", "Midtown Center")
    assert is_jfk_trip("Midtown East", "JFK Airport")
    assert not is_jfk_trip("LaGuardia Airport", "Midtown East")


def test_split_is_reproducible_and_disjoint():
    train, test = train_test_split(100, 0.2, seed=7)
    assert (len(train), len(test)) == (80, 20)
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(100))
    np.testing.assert_array_equal(train, train_test_split(100, 0.2, seed=7)[0])


def test_jfk_manhattan(trips):
    # row 3: JFK Airport -> Midtown Center (Manhattan); row 5: Midtown East (Manhattan) -> JFK Airport
    assert jfk_manhattan(trips).tolist() == [False, False, True, False, True]


def test_boroughs_survive_subset(trips):
    kept, _ = drop_impossible(trips)
    assert kept.dropoff_borough == ["Manhattan", "Manhattan", "Manhattan", "Queens"]
    assert jfk_manhattan(kept).tolist() == [False, False, True, True]
