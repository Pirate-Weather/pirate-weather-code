import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import zarr

rtma = importlib.import_module("ingest.RTMA_Local_Ingest")

GRID = (200, 200)
HOURS = 3


def test_hourly_store_of_another_shape_is_never_published(tmp_path, monkeypatch):
    """The merge reads its tiles straight from the hourly stores. One on another grid
    was cropped to the first store's, and one with two steps lost the second, without
    an error, so an hour's values would be served for the wrong places or time. Good
    hours must merge in time order, and a wrong shape must publish nothing.
    """
    base_time = pd.Timestamp("2026-12-25 10:00")
    monkeypatch.setattr(rtma, "forecast_process_dir", str(tmp_path / "process"))
    monkeypatch.setattr(rtma, "tmp_dir", str(tmp_path / "process" / "Downloads"))
    monkeypatch.setattr(rtma, "historic_path", str(tmp_path / "history"))
    monkeypatch.setattr(rtma, "save_type", "Download")
    monkeypatch.setattr(rtma, "RTMA_TIME_STEPS", HOURS)
    monkeypatch.setattr(
        rtma, "Herbie_latest", lambda **kwargs: SimpleNamespace(date=base_time)
    )
    for hour in range(HOURS):
        valid_time = base_time - pd.Timedelta(hours=HOURS - 1 - hour)
        stamp = valid_time.strftime(rtma.HOURLY_STORE_TIMESTAMP_FORMAT)
        newest = zarr.open_group(
            tmp_path / "history" / f"RTMA_Hist_{stamp}.zarr", mode="w"
        )
        for var_index, var in enumerate(rtma.hourly_store_vars):
            # Small whole numbers, which the store's rounding keeps exact
            value = valid_time.timestamp() if var == "time" else var_index + hour
            newest.create_array(
                var, shape=(1, *GRID), chunks=(1, 200, 200), dtype="float32"
            )[:] = value

    def run(name):
        monkeypatch.setattr(rtma, "forecast_path", str(tmp_path / name))
        rtma.main()

    run("good")
    published = tmp_path / "good" / rtma.ingest_version
    pointer = json.loads((published / "RTMA.current.json").read_text())
    store = zarr.open_array(published / pointer["store"], mode="r")
    for var_index in range(len(rtma.zarr_vars)):
        np.testing.assert_array_equal(
            store[var_index, :, 199, 199],
            var_index + 1 + np.arange(HOURS),
        )

    for shape in ((2, *GRID), (1, GRID[0] + 5, GRID[1])):
        del newest["t2m"]
        newest.create_array("t2m", shape=shape, chunks=(1, 200, 200), dtype="float32")[
            :
        ] = 280.0
        with pytest.raises(RuntimeError, match=f"RTMA_Hist_{stamp}.zarr .*t2m"):
            run("bad")
    assert not list((tmp_path / "bad").rglob("*.json"))
