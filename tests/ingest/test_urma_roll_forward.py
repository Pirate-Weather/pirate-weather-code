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
# 1 x 3 final shards and 1 x 2 full-merge tiles, so a tile is never the whole grid.
# Whole shards, as the real grid is: dask drops rows on a grid just over one shard.
GRID = (100, 300)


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
            values[:, 100:200] = np.nan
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


def test_urma_runs_publish_the_full_merge_whichever_path_they_take(tmp_path, run_urma):
    """URMA builds most stores from the one it published before. Whatever a run
    does (roll forward, the daily rebuild, or a fallback because the previous
    store is too old, damaged, incomplete or not what this code writes), the
    published store must be exactly the full merge of the hourly stores, or
    readers would get values that depend on the history of runs.
    """
    # (newest analysis hour, what to do to the previous store, expected log text)
    runs = [
        ("2026-12-24 10:00", None, "Full merge of the hourly stores: no readable"),
        ("2026-12-24 17:00", None, "previous store is 7 h behind"),
        ("2026-12-24 18:00", None, "reusing 11 hours"),
        ("2026-12-24 20:00", None, "reusing 10 hours"),
        ("2026-12-25 00:00", None, "first analysis hour of a UTC day"),
        ("2026-12-25 06:00", None, "reusing 6 hours"),
        ("2026-12-25 12:00", None, "reusing 6 hours"),
        ("2026-12-25 13:00", "truncate shard", "Rolling forward failed"),
        (
            "2026-12-25 14:00",
            "delete shard",
            "shards of the previous store are missing",
        ),
        ("2026-12-25 15:00", "other precision", "rounded to a different precision"),
        ("2026-12-25 16:00", "bad times", "Full merge of the hourly stores: previous"),
        ("2026-12-25 17:00", "other chunks", "different dtype, chunk or shard layout"),
        ("2026-12-25 18:00", "other shards", "different dtype, chunk or shard layout"),
        ("2026-12-25 19:00", "other dtype", "different dtype, chunk or shard layout"),
        (
            "2026-12-25 20:00",
            "other hours",
            "Full merge of the hourly stores: previous",
        ),
        ("2026-12-25 21:00", "other grid", "Rolling forward failed"),
    ]
    previous_store = None
    for newest_hour, change, expected_log in runs:
        if change in ("truncate shard", "delete shard"):
            shard = previous_store / "c" / "0" / "0" / "0" / "2"
            if change == "delete shard":
                shard.unlink()
            else:
                shard.write_bytes(shard.read_bytes()[: shard.stat().st_size // 2])
        elif change is not None:
            metadata = json.loads((previous_store / "zarr.json").read_text())
            if change == "other precision":
                metadata["attributes"]["keepbits"][0] += 1
            elif change == "bad times":
                metadata["attributes"]["time"] = "not a list of times"
            elif change == "other chunks":
                metadata["codecs"][0]["configuration"]["chunk_shape"][-1] = 10
            elif change == "other shards":
                metadata["chunk_grid"]["configuration"]["chunk_shape"][-1] = 300
            elif change == "other dtype":
                metadata["data_type"] = "float64"
            elif change == "other hours":
                metadata["shape"][1] += 1
            elif change == "other grid":
                metadata["shape"][-1] = 200
            (previous_store / "zarr.json").write_text(json.dumps(metadata))

        previous_store, log = run_urma(newest_hour)
        assert expected_log in log, (newest_hour, log)
        assert store_digest(previous_store) == full_merge_digest(
            tmp_path, newest_hour
        ), newest_hour

    # An hour inside the reused window that this run had to archive again was
    # lost and rebuilt, so the previous store's copy of it must not be reused.
    next_times = (
        pd.Timestamp("2026-12-25 22:00").timestamp()
        - 3600 * np.arange(HISTORY_HOURS, -1, -1)
    ).astype("int64")
    published = zarr.open_array(previous_store, mode="r")
    assert urma.reusable_hours(published, next_times, [next_times[-1]])[0] == 11
    assert urma.reusable_hours(published, next_times, [next_times[4]]) == (
        0,
        "an hour the previous store covers was archived again by this run",
    )
