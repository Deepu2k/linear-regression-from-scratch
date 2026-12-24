"""Loading the taxi trips and turning them into a feature matrix."""

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

# 6,433 NYC yellow and green taxi trips from March 2019 (NYC Taxi & Limousine Commission trip
# records), as packaged in the seaborn-data repository. Pinned by checksum.
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv"
DATA_SHA256 = "08d6d71784dbaa2651fee37fc03389754194c05d72d2d19cbc2c799dea6ac09d"

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "taxis.csv"


class ChecksumMismatch(Exception):
    pass


def download(path: Path = RAW_PATH, url: str = DATA_URL, expected_sha256: str = DATA_SHA256) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL
        tmp.replace(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ChecksumMismatch(f"{path}: sha256 {actual}, expected {expected_sha256}. Delete it, then rerun.")
    return path


@dataclass
class Trips:
    """One entry per trip. Numbers are NumPy arrays; text columns are lists."""

    distance: np.ndarray  # miles
    duration: np.ndarray  # minutes, from pickup and dropoff times
    fare: np.ndarray  # dollars: the metered fare, without tip, tolls or surcharges
    pickup_zone: list[str]
    dropoff_zone: list[str]
    pickup: list[str]
    pickup_borough: list[str]
    dropoff_borough: list[str]

    def __len__(self) -> int:
        return len(self.fare)

    def subset(self, mask: np.ndarray) -> "Trips":
        idx = np.flatnonzero(mask)
        return Trips(
            self.distance[idx],
            self.duration[idx],
            self.fare[idx],
            [self.pickup_zone[i] for i in idx],
            [self.dropoff_zone[i] for i in idx],
            [self.pickup[i] for i in idx],
            [self.pickup_borough[i] for i in idx],
            [self.dropoff_borough[i] for i in idx],
        )


def load_trips(path: Path) -> Trips:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    minutes = [
        (datetime.fromisoformat(r["dropoff"]) - datetime.fromisoformat(r["pickup"])).total_seconds() / 60
        for r in rows
    ]
    return Trips(
        distance=np.array([float(r["distance"]) for r in rows]),
        duration=np.array(minutes),
        fare=np.array([float(r["fare"]) for r in rows]),
        pickup_zone=[r["pickup_zone"] for r in rows],
        dropoff_zone=[r["dropoff_zone"] for r in rows],
        pickup=[r["pickup"] for r in rows],
        pickup_borough=[r["pickup_borough"] for r in rows],
        dropoff_borough=[r["dropoff_borough"] for r in rows],
    )


def drop_impossible(trips: Trips) -> tuple[Trips, int]:
    """Remove trips that ended the moment they started (duration 0). Everything else stays,
    including zero-distance trips: they are real records, and they show up in the error analysis."""
    keep = trips.duration > 0
    return trips.subset(keep), int((~keep).sum())


def is_jfk_trip(pickup_zone: str, dropoff_zone: str) -> bool:
    return "JFK Airport" in (pickup_zone, dropoff_zone)


def jfk_manhattan(trips: Trips) -> np.ndarray:
    """True for trips between JFK Airport and Manhattan, in either direction.

    These have a flat fare ($52 in 2019) instead of the meter, so the distance-and-time formula
    doesn't apply to them.
    """
    return np.array(
        [
            (pz == "JFK Airport" and db == "Manhattan") or (dz == "JFK Airport" and pb == "Manhattan")
            for pz, dz, pb, db in zip(
                trips.pickup_zone,
                trips.dropoff_zone,
                trips.pickup_borough,
                trips.dropoff_borough,
                strict=True,
            )
        ]
    )


FEATURES = ["distance (miles)", "duration (minutes)"]
FEATURES_WITH_JFK = [*FEATURES, "JFK trip (0/1)"]


def feature_matrix(trips: Trips, *, jfk: bool = False) -> np.ndarray:
    """Columns: distance, duration, and optionally a 0/1 flag for trips to or from JFK."""
    cols = [trips.distance, trips.duration]
    if jfk:
        pairs = zip(trips.pickup_zone, trips.dropoff_zone, strict=True)
        cols.append(np.array([is_jfk_trip(p, d) for p, d in pairs], dtype=float))
    return np.column_stack(cols)


def train_test_split(n: int, test_fraction: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle row indices once with a fixed seed, so every run uses the same split."""
    order = np.random.default_rng(seed).permutation(n)
    n_test = round(n * test_fraction)
    return np.sort(order[n_test:]), np.sort(order[:n_test])
