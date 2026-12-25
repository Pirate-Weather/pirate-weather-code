import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

urma = importlib.import_module("ingest.URMA_Local_Ingest")

HOURS = 6
GRID = (10, 15)
# 2026-12-24 20:00 UTC, so six hourly runs from here cross a UTC midnight
FIRST_RUN = 1798142400


def run_times(newest: int) -> np.ndarray:
    return newest - 3600 * np.arange(HOURS - 1, -1, -1)


def hourly_store(tmp_path: Path, hour: int) -> dict:
    """One hour of every variable, as the hourly history stores hold it."""
    values = np.random.default_rng(hour).normal(280, 20, (len(urma.zarr_vars), *GRID))
    values[0, 0, :3] = np.nan
    store = {}
    for index, var in enumerate(urma.zarr_vars):
        array = zarr.create_array(
            tmp_path / f"hour_{hour}_{var}.zarr",
            shape=(1, *GRID),
            chunks=(1, *GRID),
            dtype="float32",
            overwrite=True,
        )
        array[0] = values[index]
        store[var] = array
    return store


def write_store(tmp_path: Path, name: str, newest: int, previous=None, reused=0):
    times = run_times(newest)
    stores = [hourly_store(tmp_path, int(hour)) for hour in times[reused:]]
    path = tmp_path / name
    urma.write_merged_store(str(path), previous if reused else None, stores, times, 2)
    return zarr.open_array(path, mode="r")


def store_digest(array) -> str:
    root = Path(array.store.root)
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_file():
            digest.update(str(file.relative_to(root)).encode() + file.read_bytes())
    return digest.hexdigest()


def test_rolled_store_is_the_full_merge(tmp_path):
    """Reusing the previous published store must give exactly the store a full
    merge gives, hour after hour, or readers would see values that depend on
    how many times a store was rolled. Also pins the daily rebuild: the first
    run of a UTC day does not reuse yesterday's store.
    """
    previous = write_store(tmp_path, "run0", FIRST_RUN)
    paths = []
    for run in range(1, 6):
        newest = FIRST_RUN + 3600 * run
        reused, reason = urma.reusable_hours(previous, run_times(newest))
        paths.append("roll" if reused else reason)
        rolled = write_store(tmp_path, f"rolled{run}", newest, previous, reused)
        full = write_store(tmp_path, f"full{run}", newest)
        assert store_digest(rolled) == store_digest(full)
        previous = rolled

    assert paths == [
        "roll",
        "roll",
        "roll",
        "first run of the UTC day rebuilds from the hourly stores",
        "roll",
    ]


def test_roll_after_missed_runs(tmp_path):
    """A few missed runs are caught up by reading only the missing hours; a long
    gap is not trusted to the previous store."""
    previous = write_store(tmp_path, "run0", FIRST_RUN - 3600 * 12)
    newest = FIRST_RUN - 3600 * 9
    reused, _ = urma.reusable_hours(previous, run_times(newest))
    assert reused == HOURS - 3
    rolled = write_store(tmp_path, "rolled", newest, previous, reused)
    assert store_digest(rolled) == store_digest(write_store(tmp_path, "full", newest))

    too_old = urma.reusable_hours(previous, run_times(FIRST_RUN - 3600 * 5))
    assert too_old[0] == 0 and "h behind" in too_old[1]


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"variables": ["a"]}, "different variables"),
        ({"keepbits": [1]}, "different precision"),
        ({"time": [1, 2, 3]}, "different number of times"),
        ({"time": [0, 1, 2, 3, 4, FIRST_RUN]}, "do not line up"),
    ],
)
def test_unexpected_previous_store_is_not_reused(tmp_path, change, reason):
    """A store this code would not have written (other variables, precision or
    hours) must lead to a full merge, never to a mixed store."""
    previous = write_store(tmp_path, "run0", FIRST_RUN)

    changed = SimpleNamespace(
        shape=previous.shape,
        dtype=previous.dtype,
        chunks=previous.chunks,
        shards=previous.shards,
        attrs={**previous.attrs, **change},
    )
    reused, why = urma.reusable_hours(changed, run_times(FIRST_RUN + 3600))
    assert reused == 0 and reason in why


def test_other_layout_is_not_reused(tmp_path):
    """A previous store with another chunk layout or hour count is rebuilt."""
    previous = write_store(tmp_path, "run0", FIRST_RUN)

    rechunked = SimpleNamespace(
        shape=previous.shape,
        dtype=previous.dtype,
        chunks=(1, 1, 1, 1),
        shards=previous.shards,
        attrs=previous.attrs,
    )
    assert urma.reusable_hours(rechunked, run_times(FIRST_RUN + 3600))[0] == 0
    longer = np.append(run_times(FIRST_RUN + 3600), FIRST_RUN + 7200)
    assert urma.reusable_hours(previous, longer)[0] == 0
