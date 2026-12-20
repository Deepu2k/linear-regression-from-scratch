"""Looking at the biggest misses one by one, and saying in plain words what went on."""

from dataclasses import dataclass

import numpy as np

from linreg.data import Trips, is_jfk_trip

JFK_FLAT_FARE = 52.0  # 2019 flat fare between JFK and Manhattan, before tolls and surcharges


def suspicious(trips: Trips) -> np.ndarray:
    """Records that can't describe a real metered ride: 0 miles, or under a minute."""
    return (trips.distance == 0) | (trips.duration < 1)


def explain(distance: float, duration: float, fare: float, pickup: str, dropoff: str, residual: float) -> str:
    """A best guess at why the model missed, from what is in the record."""
    if distance == 0:
        return "0 miles recorded: the fare can't come from the meter"
    if duration < 1:
        return f"trip lasted {duration * 60:.0f} seconds: the trip details are broken"
    if is_jfk_trip(pickup, dropoff) and fare == JFK_FLAT_FARE:
        return "JFK flat fare: $52 whatever the distance, so the meter formula doesn't apply"
    if residual < 0:
        return "charged less than distance and time suggest (flat or negotiated fare?)"
    return "charged more than distance and time suggest (waiting, detours, out-of-city rate?)"


@dataclass
class Miss:
    row: int
    fare: float
    predicted: float
    residual: float  # actual - predicted: positive means the model guessed too low
    distance: float
    duration: float
    pickup_zone: str
    dropoff_zone: str
    reason: str


def worst_errors(trips: Trips, rows: np.ndarray, predicted: np.ndarray, k: int = 10) -> list[Miss]:
    residual = trips.fare[rows] - predicted
    order = np.argsort(-np.abs(residual), kind="stable")[:k]
    misses = []
    for i in order:
        j = int(rows[i])
        args = (
            trips.distance[j],
            trips.duration[j],
            trips.fare[j],
            trips.pickup_zone[j],
            trips.dropoff_zone[j],
        )
        misses.append(
            Miss(
                row=j,
                fare=float(trips.fare[j]),
                predicted=float(predicted[i]),
                residual=float(residual[i]),
                distance=float(trips.distance[j]),
                duration=float(trips.duration[j]),
                pickup_zone=trips.pickup_zone[j] or "(blank)",
                dropoff_zone=trips.dropoff_zone[j] or "(blank)",
                reason=explain(*args, residual=float(residual[i])),
            )
        )
    return misses


def to_markdown(misses: list[Miss]) -> str:
    lines = [
        "| fare | predicted | miss | miles | minutes | from | to | likely reason |",
        "| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for m in misses:
        lines.append(
            f"| ${m.fare:.2f} | ${m.predicted:.2f} | {m.residual:+.2f} | {m.distance:.2f} | {m.duration:.1f} "
            f"| {m.pickup_zone} | {m.dropoff_zone} | {m.reason} |"
        )
    return "\n".join(lines)
