"""Times that aren't Unix seconds are refused when they come in, not per request."""

import asyncio
import json
import logging

import numpy as np
import pytest
import zarr
from fastapi import Request

import API.responseLocal as response
from API.constants.model_const import GFS, NBM
from API.constants.shared_const import HISTORY_PERIODS
from API.io.store_reader import (
    load_stores,
    local_store_root,
    refresh_stores,
)

THIS_HOUR = 1_798_113_600  # the clock the test runs at


def _publish(root, name, stamp, times, columns, grid, fill_value=280.0):
    """Publish one version of a store with the same value in every cell."""
    version = f"{name}/{stamp}.zarr"
    zarr.create_array(
        store=str(root / version),
        shape=(max(columns.values()), len(times), *grid),
        chunks=(max(columns.values()), len(times), 100, 100),
        dtype="float32",
        fill_value=fill_value,
        attributes={"time": [int(t) for t in times]},
    )
    (root / f"{name}.current.json").write_text(json.dumps({"store": version}))
    return version


def _sources(stores):
    """flags.sources of a whole request."""
    response.app.state.stores = stores
    request = Request(
        {
            "type": "http",
            "app": response.app,
            "scheme": "http",
            "server": ("testserver", 80),
            "path": "/forecast/key/45.42,-75.70",
            "query_string": b"version=2",
            "headers": [],
        }
    )
    reply = asyncio.run(
        response.PW_Forecast(request, location="45.42,-75.70", version="2")
    )
    assert reply.status_code == 200
    return json.loads(reply.body)["flags"]["sources"]


def test_store_with_implausible_times_is_refused_and_requests_survive(
    tmp_path, monkeypatch, caplog
):
    """One model published with its times in milliseconds failed every request
    that read it: the run time can't be converted to a date. The version must be
    refused when it is opened. A worker that just started has no older one, so it
    must start without the model and answer from the others, then take the next
    good version. After that a bad version must leave the good one in use. Cells
    a model doesn't cover are blank, which must not count as a bad time.
    """
    gfs_times = THIS_HOUR + 3600 * (np.arange(528) - HISTORY_PERIODS["GFS"])
    nbm_times = THIS_HOUR + 3600 * np.arange(193)
    nbm_grid = (1597, 2345)
    root = local_store_root(str(tmp_path))
    logger = logging.getLogger("test")
    monkeypatch.setattr(response, "force_now", THIS_HOUR)
    monkeypatch.setattr(response.app.state, "stores", None, raising=False)
    _publish(tmp_path, "GFS", "good", gfs_times, GFS, (721, 1440))
    bad = _publish(tmp_path, "NBM", "ms", nbm_times * 1000, NBM, nbm_grid)

    def poll():
        asyncio.run(refresh_stores(stores, root, "PROD", logger=logger))

    def errors():
        return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]

    stores, _ = asyncio.run(
        load_stores(
            stage="PROD",
            save_dir=str(tmp_path),
            use_etopo=False,
            save_type="Download",
            s3_bucket="",
            logger=logger,
        )
    )
    poll()
    assert stores.NBM_Zarr is None
    assert len(errors()) == 1 and bad in errors()[0]  # once, not on every poll
    sources = _sources(stores)
    assert "gfs" in sources and "nbm" not in sources

    good = _publish(tmp_path, "NBM", "good", nbm_times, NBM, nbm_grid)
    poll()
    assert stores.NBM_Zarr.version == good
    assert "nbm" in _sources(stores)

    # datetime64's NaT as an integer, in the first row only
    nat_first = np.concatenate([[np.iinfo("int64").min], nbm_times[1:]])
    caplog.clear()
    _publish(tmp_path, "NBM", "nat", nat_first, NBM, nbm_grid)
    poll()
    assert stores.NBM_Zarr.version == good
    assert len(errors()) == 1 and f"keeping {good}" in errors()[0]
    assert "nbm" in _sources(stores)

    blank = _publish(tmp_path, "NBM", "blank", nbm_times, NBM, nbm_grid, np.nan)
    poll()
    assert stores.NBM_Zarr.version == blank


@pytest.mark.parametrize("value", ["", "0", "false", "No", " off "])
def test_fixed_clock_can_be_switched_off(value):
    """force_now was an on/off setting, so existing setups hold these values.
    Read as a time, "false" failed every request and "0" answered as if it were
    1970.
    """
    assert response._parse_force_now(value) is None


@pytest.mark.parametrize("value", ["true", "1", "2026-12-24", "1798113600000"])
def test_invalid_fixed_clock_stops_the_start(value):
    """A value that isn't a Unix time must stop the start and say why, rather
    than fail every request or answer them for 1970."""
    assert response._parse_force_now("1798113600") == 1798113600
    with pytest.raises(ValueError, match="force_now=.*Unix time in seconds"):
        response._parse_force_now(value)
