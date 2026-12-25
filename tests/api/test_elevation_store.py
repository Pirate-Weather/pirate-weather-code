"""The elevation grid is opened by every stage that serves requests."""

import asyncio

import numpy as np
import pytest
import zarr

from API.io import store_reader


@pytest.mark.parametrize("stage", ["PROD", "TIMEMACHINE"])
def test_serving_stages_open_the_elevation_grid(tmp_path, monkeypatch, stage):
    """Without this, a stage left out of load_stores answers every request with
    elevation 0 and still lists ETOPO1 as a source, as time machine did."""
    monkeypatch.setenv("SKIP_ERA5", "1")
    grid = zarr.create_array(
        str(tmp_path / f"{store_reader.ETOPO_STORE_NAME}.zarr"),
        shape=(2, 3),
        dtype="float32",
    )
    grid[:] = np.arange(6, dtype="float32").reshape(2, 3)

    async def read_cell():
        stores, _ = await store_reader.load_stores(
            stage=stage,
            save_dir=str(tmp_path),
            use_etopo=True,
            save_type="Download",
            s3_bucket="",
        )
        return await stores.ETOPO_f[1, 2].read()

    assert asyncio.run(read_cell()) == 5
