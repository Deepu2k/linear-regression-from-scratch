"""Business rules applied on top of the straight line.

Some fares aren't set by the meter at all. A linear model can't learn "ignore distance for these
trips" (adding a JFK yes/no feature only shifts the price by a fixed amount), so the flat fare is a
rule: for trips between JFK and Manhattan, the prediction is $52, whatever the line says.
"""

import numpy as np

from linreg.errors import JFK_FLAT_FARE


def apply_flat_fare(predicted: np.ndarray, flat: np.ndarray, fare: float = JFK_FLAT_FARE) -> np.ndarray:
    """Replace the model's prediction with the flat fare wherever `flat` is True."""
    if predicted.shape != flat.shape:
        raise ValueError(f"{predicted.shape=} does not match {flat.shape=}")
    return np.where(flat, fare, predicted)
