import hashlib
import importlib
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import zarr

urma = importlib.import_module("ingest.URMA_Local_Ingest")

HISTORY_HOURS = 11
# 2 x 2 final shards, so a roll reads tiles in both directions. Whole shards, as
# the real grid is: dask drops rows on a grid just over one shard.
GRID = (200, 200)


def archive_hour(history_dir: Path, hour: pd.Timestamp) -> None:
    """One hourly history store, as the ingest archives it."""
    name = "URMA_Hist_" + hour.strftime(urma.HOURLY_STORE_TIMESTAMP_FORMAT) + ".zarr"
    if (history_dir / name).exists():
        return
    unix_time = int(hour.timestamp())
    rng = np.random.default_rng(unix_time)
    group = zarr.open_group(history_dir / name, mode="w")
    for var in urma.hourly_store_vars:
        values = rng.normal(280, 20, GRID).astype("float32")
        if var == "time":
            values[:] = unix_time
        else:
            values[:5, :5] = np.nan
            values[100:200, :100] = np.nan
        array = group.create_array(
            var, shape=(1, *GRID), chunks=(1, 200, 200), dtype="float32"
        )
        array[0] = values


@pytest.fixture
def run_urma(tmp_path, monkeypatch, caplog):
    """Run the real ``main()`` for an analysis hour against local remotes and
    return ``(published store path, log text)``."""
    monkeypatch.setattr(urma, "historic_process_dir", str(tmp_path / "process"))
    monkeypatch.setattr(urma, "tmp_dir", str(tmp_path / "process" / "Downloads"))
    monkeypatch.setattr(urma, "forecast_path", str(tmp_path / "published"))
    monkeypatch.setattr(urma, "historic_path", str(tmp_path / "history"))
    monkeypatch.setattr(urma, "save_type", "Download")
    monkeypatch.setattr(urma, "his_period", HISTORY_HOURS)
    published = tmp_path / "published" / urma.ingest_version

    def run(newest_hour: str):
        base_time = pd.Timestamp(newest_hour)
        for hours_back in range(HISTORY_HOURS + 1):
            archive_hour(
                tmp_path / "history", base_time - pd.Timedelta(hours=hours_back)
            )
        monkeypatch.setattr(
            urma, "Herbie_latest", lambda **kwargs: SimpleNamespace(date=base_time)
        )
        caplog.clear()
        with caplog.at_level(logging.INFO):
            urma.main()
        pointer = json.loads((published / "URMA_Hist.current.json").read_text())
        return published / pointer["store"], caplog.text

    return run


def full_merge_digest(tmp_path: Path, newest_hour: str) -> str:
    """Digest of the store a full merge of the hourly stores gives."""
    hours = [
        pd.Timestamp(newest_hour) - pd.Timedelta(hours=hours_back)
        for hours_back in range(HISTORY_HOURS, -1, -1)
    ]
    stores = [
        dict(
            zarr.open_group(
                tmp_path
                / "history"
                / f"URMA_Hist_{hour.strftime(urma.HOURLY_STORE_TIMESTAMP_FORMAT)}.zarr",
                mode="r",
            ).arrays()
        )
        for hour in hours
    ]
    path = tmp_path / "reference"
    shutil.rmtree(path, ignore_errors=True)
    urma.write_merged_store(
        str(path), None, stores, np.asarray([int(h.timestamp()) for h in hours]), 4
    )
    return store_digest(path)


def store_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_file():
            digest.update(str(file.relative_to(root)).encode() + file.read_bytes())
    return digest.hexdigest()


def test_urma_runs_publish_the_full_merge_whichever_path_they_take(
    tmp_path, run_urma, monkeypatch, caplog
):
    """URMA builds most stores from the one it published before. Whatever a run
    does (roll forward, the daily rebuild, or a fallback because the previous
    store is too old, damaged or incomplete), the published store must be
    exactly the full merge of the hourly stores, or readers would get values that
    depend on the history of runs. A roll that quietly fell back would publish
    the right store too, so each run must also take the path it is expected to,
    and a coding mistake in the roll must fail the run instead of falling back.
    """
    full = "Full merge of the hourly stores: "
    # (newest analysis hour, damage to the previous store, expected log, roll fails)
    runs = [
        ("2026-12-24 10:00", None, full + "no readable previous store", False),
        ("2026-12-24 17:00", None, full + "previous store is 7 h behind", False),
        ("2026-12-24 18:00", None, "reusing 11 hours", False),
        ("2026-12-25 00:00", None, full + "first analysis hour of a UTC day", False),
        ("2026-12-25 06:00", None, "reusing 6 hours", False),
        ("2026-12-25 12:00", None, "reusing 6 hours", False),
        ("2026-12-25 13:00", "truncate shard", "reusing 11 hours", True),
        ("2026-12-25 14:00", "delete shard", "shards of the previous store are", True),
        ("2026-12-25 15:00", "other grid", "Previous URMA store grid", True),
    ]
    previous_store = None
    for newest_hour, damage, expected_log, roll_fails in runs:
        shard = previous_store / "c" / "0" / "0" / "1" / "1" if damage else None
        if damage == "truncate shard":
            shard.write_bytes(shard.read_bytes()[: shard.stat().st_size // 2])
        elif damage == "delete shard":
            shard.unlink()
        elif damage == "other grid":
            tamper(
                previous_store, lambda metadata: metadata["shape"].__setitem__(3, 100)
            )

        previous_store, log = run_urma(newest_hour)

        assert expected_log in log, (newest_hour, log)
        assert ("Rolling forward failed" in log) == roll_fails, (newest_hour, log)
        assert store_digest(previous_store) == full_merge_digest(
            tmp_path, newest_hour
        ), newest_hour

    def mistaken_merge(*args):
        raise KeyError("not a problem with the previous store")

    monkeypatch.setattr(urma, "merge_hourly_stores", mistaken_merge)
    with pytest.raises(KeyError):
        run_urma("2026-12-25 16:00")
    # The mistake was met while rolling forward, not in the full merge
    assert "reusing 11 hours" in caplog.text
    assert "Rolling forward failed" not in caplog.text


def tamper(store: Path, change) -> None:
    """Edit a published store's zarr.json in place."""
    metadata = json.loads((store / "zarr.json").read_text())
    change(metadata)
    (store / "zarr.json").write_text(json.dumps(metadata))


def test_previous_store_that_this_code_would_not_write_is_not_reused(
    tmp_path, run_urma
):
    """A published store with other variables' precision, times, layout or hours
    must lead to a full merge, never to a store that mixes the two. So must an
    hour inside the reused window that the run had to archive again, because it
    was lost and rebuilt.
    """
    published, _ = run_urma("2026-12-25 10:00")
    next_times = (
        pd.Timestamp("2026-12-25 11:00").timestamp()
        - 3600 * np.arange(HISTORY_HOURS, -1, -1)
    ).astype("int64")

    def decision(change=None, archived=()):
        copy = tmp_path / "tampered"
        shutil.rmtree(copy, ignore_errors=True)
        copy.mkdir()
        shutil.copy(published / "zarr.json", copy / "zarr.json")
        if change:
            tamper(copy, change)
        return urma.reusable_hours(
            zarr.open_array(copy, mode="r"), next_times, list(archived)
        )

    def attributes(key, value):
        return lambda metadata: metadata["attributes"].__setitem__(key, value)

    assert decision(archived=[next_times[-1]]) == (11, "previous store is 1 h behind")
    assert decision(archived=[next_times[-2]]) == (
        0,
        "an hour the previous store covers was archived again by this run",
    )
    times = json.loads((published / "zarr.json").read_text())["attributes"]["time"]
    shifted = [*times[:5], times[5] + 1, *times[6:]]
    layout = "previous store has a different dtype, chunk or shard layout"
    for change, reason in (
        (attributes("keepbits", [1] * 9), "rounded to a different precision"),
        (attributes("variables", ["a"]), "holds different variables"),
        (attributes("time", shifted), "hours do not line up"),
        (attributes("time", times[1:]), "different number of times"),
        (lambda m: m.__setitem__("data_type", "float64"), layout),
        (
            lambda m: m["codecs"][0]["configuration"]["chunk_shape"].__setitem__(3, 10),
            layout,
        ),
        (
            lambda m: m["chunk_grid"]["configuration"]["chunk_shape"].__setitem__(
                3, 200
            ),
            layout,
        ),
        (
            lambda m: m["shape"].__setitem__(1, 13),
            "previous store is (9, 13, 200, 200)",
        ),
    ):
        hours, why = decision(change)
        assert hours == 0 and reason in why, (reason, why)

    # A malformed attribute is one of the errors main() turns into a full merge
    with pytest.raises(urma.PREVIOUS_STORE_ERRORS):
        decision(attributes("time", "not a list of times"))


@pytest.mark.parametrize(
    "var, shape",
    [
        ("t2m", (2, *GRID)),
        ("t2m", (1, GRID[0] + 5, GRID[1])),
        (urma.zarr_vars[0], (1, GRID[0] + 5, GRID[1])),
    ],
)
def test_hourly_store_of_another_shape_is_never_published(
    tmp_path, run_urma, var, shape
):
    """A new hour on another grid, or with two steps, was cropped to the first
    store's grid or lost a step, and published. It must fail the run with a message
    that names it, also when the run starts by rolling the previous store forward,
    whose fallback would otherwise publish the cropped hour from the full merge.
    """
    published, _ = run_urma("2026-12-25 10:00")
    new_hour = pd.Timestamp("2026-12-25 11:00")
    archive_hour(tmp_path / "history", new_hour)
    name = f"URMA_Hist_{new_hour.strftime(urma.HOURLY_STORE_TIMESTAMP_FORMAT)}.zarr"
    group = zarr.open_group(tmp_path / "history" / name, mode="a")
    del group[var]
    array = group.create_array(var, shape=shape, chunks=(1, 200, 200), dtype="float32")
    array[:] = 280.0

    with pytest.raises(RuntimeError, match=f"{name} holds shapes .*{var}"):
        run_urma("2026-12-25 11:00")
    pointer = json.loads((published.parents[1] / "URMA_Hist.current.json").read_text())
    assert pointer["store"].endswith(published.name)
