import numpy as np
import pytest

from linreg.rules import apply_flat_fare


def test_flat_fare_replaces_only_flagged_trips():
    predicted = np.array([10.0, 77.4, 45.0, 8.0])
    flat = np.array([False, True, True, False])
    np.testing.assert_array_equal(apply_flat_fare(predicted, flat), [10.0, 52.0, 52.0, 8.0])


def test_original_predictions_are_not_changed():
    predicted = np.array([77.4])
    apply_flat_fare(predicted, np.array([True]))
    assert predicted[0] == 77.4


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        apply_flat_fare(np.array([1.0, 2.0]), np.array([True]))
