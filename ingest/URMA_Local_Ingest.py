"""URMA analysis ingest with short-term history.

Downloads hourly URMA analyses (2.5 km CONUS Lambert conformal grid, one analysis
per hour, published several hours after its valid time) for 2 m temperature,
dew point and specific humidity, 10 m wind and gust, surface pressure,
visibility and total cloud cover. Each hour is transformed like RTMA-RU
(derived 2 m relative humidity, earth-relative winds) and archived as its own
``URMA_Hist_<time>.zarr``; the last ``HISTORY_PERIODS["URMA"]`` hours are then
merged into ``URMA_Hist.zarr`` and published with ``URMA_Hist.time.pickle``. The
store runs from the newest analysis minus the history period up to the newest
analysis.

Alexander Rey, August 2026
"""

import json
import logging
import os
import shutil
import time
import warnings

import dask.array as da
import numpy as np
import obstore
import pandas as pd
import xarray as xr
import zarr
from herbie import Herbie
from herbie.fast import Herbie_latest
from metpy.calc import relative_humidity_from_specific_humidity
from metpy.units import units

from API.constants.shared_const import HISTORY_PERIODS, INGEST_VERSION_STR
from API.ingest_grib_utils import download_and_validate_subset
from API.ingest_utils import (
    CHUNK_SIZES,
    FINAL_CHUNK_SIZES,
    FINAL_SHARD_SIZES,
    VALID_DATA_MAX,
    VALID_DATA_MIN,
    close_store,
    configure_herbie_request_timeouts,
    configure_zarr_writes,
    download_history_stores,
    earth_relative_wind_components,
    history_store_exists,
    make_herbie_save_dir,
    map_history_stores,
    mask_invalid_data,
    open_history_arrays,
    open_remote,
    pad_to_chunk_size,
    positive_int_env,
    publish_history_store,
    publish_ingest_run,
    read_published_run_time,
    shard_whole_variables,
    write_final_zarr,
)

warnings.filterwarnings("ignore", "This pattern is interpreted")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)

# %% Model constants
URMA_SOURCE_PRIORITY = ["aws", "nomads"]
# The history stores are downloaded before the merge, so these threads only read
# local files; 8 is the count the deployed job runs with.
DEFAULT_ZARR_WORKERS = 8
DEFAULT_ZARR_CONCURRENCY = 8
# URMA is typically published several hours after its valid time. Search far
# enough back (hourly cycles) to cover that delay instead of assuming a recent file.
URMA_LATEST_SEARCH_CYCLES = 12
# Specific humidity (SPFH) is only downloaded to derive relative humidity.
URMA_MATCH_STRINGS = (
    ":((DPT|TMP|SPFH):2 m above ground:)"
    "|:(GUST:10 m above ground:)"
    "|:(UGRD:10 m above ground:)"
    "|:(VGRD:10 m above ground:)"
    "|:((VIS|PRES):surface:)"
    "|:TCDC:entire atmosphere"
)
# Hours of history before the newest analysis kept in the published store
his_period = HISTORY_PERIODS["URMA"]
HOURLY_STORE_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
# Hourly stores are padded to 25 points (1600 x 2350), as they have been since
# before the final store moved to 5 x 5 chunks, so stores already on the history
# remote still stack with new ones.
URMA_HOURLY_PAD = 25
# Tiles merged at once: each holds every variable and hour of 200 x 200 cells
URMA_MERGE_WORKERS = 4

# Variables in the published store (cfgrib short names). The API reader puts the
# valid times (the store's time attribute) in column 0, so zarr_vars[i] is
# column i + 1 of the API's URMA index map.
zarr_vars = (
    "vis",
    "i10fg",
    "sp",
    "t2m",
    "d2m",
    "rh",
    "tcc",
    "u10",
    "v10",
)
# The hourly history stores also keep a gridded UNIX-time array, which the merge
# uses to check each store holds the hour it is named for.
hourly_store_vars = ("time", *zarr_vars)

# %% Paths and configuration
ingest_version = INGEST_VERSION_STR

historic_process_dir = os.getenv("forecast_process_dir", default="/mnt/nvme/data/URMA")
tmp_dir = historic_process_dir + "/Downloads"
hist_process_path = historic_process_dir + "/URMA_Historic"

forecast_path = os.getenv("forecast_path", default="/mnt/nvme/data/Prod/URMA")
historic_path = os.getenv("historic_path", default="/mnt/nvme/data/Prod/URMA")

save_type = os.getenv("save_type", default="Download")
aws_access_key_id = os.environ.get("AWS_KEY", "")
aws_secret_access_key = os.environ.get("AWS_SECRET", "")

URMA_DOWNLOAD_RETRIES = positive_int_env("herbie_download_retries", 3)
URMA_RETRY_SLEEP_SECONDS = positive_int_env("herbie_retry_sleep_seconds", 10)


def download_urma_analysis(valid_time: pd.Timestamp, herbie_save_dir: str) -> None:
    """Download one hourly analysis GRIB subset with bounded retries and a count check.

    The wgrib2 stats gate is skipped: URMA never needed wgrib2, and the
    transform below already masks out-of-range values to NaN, which is the
    behaviour the API relies on for partially missing analysis fields.
    """
    download_and_validate_subset(
        model="urma",
        product="anl",
        search=URMA_MATCH_STRINGS,
        dataset_name=f"URMA analysis {valid_time}",
        base_time=valid_time,
        forecast_hours=[0],
        priority=URMA_SOURCE_PRIORITY,
        herbie_save_dir=herbie_save_dir,
        herbie_download_retries=URMA_DOWNLOAD_RETRIES,
        herbie_retry_sleep_seconds=URMA_RETRY_SLEEP_SECONDS,
        skip_wgrib2_validation=True,
        wgrib2_exe="",
    )


def open_previous_published_store(forecast_remote, local_dir: str):
    """Download the store URMA_Hist.current.json points at and open it, or return
    None when there is none (first run) or it cannot be read."""
    try:
        pointer = json.loads(
            bytes(obstore.get(forecast_remote, "URMA_Hist.current.json").bytes())
        )
        local_path = download_history_stores(
            forecast_remote, [pointer["store"]], local_dir
        )[0]
        return zarr.open_array(
            zarr.storage.LocalStore(local_path, read_only=True), mode="r"
        )
    except (FileNotFoundError, obstore.exceptions.NotFoundError, RuntimeError) as exc:
        logger.warning("No previous published URMA store to reuse: %s", exc)
        return None


def main() -> None:
    """Run the URMA ingest."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    # Bound Herbie request times and pace NOMADS requests (rate-limited per IP)
    configure_herbie_request_timeouts()
    zarr_store_workers = configure_zarr_writes(
        DEFAULT_ZARR_WORKERS, DEFAULT_ZARR_CONCURRENCY
    )

    process_chunk = CHUNK_SIZES["URMA"]
    final_chunk = FINAL_CHUNK_SIZES["URMA"]

    # Start each run from an empty processing directory
    shutil.rmtree(historic_process_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    forecast_remote = open_remote(
        forecast_path + "/" + ingest_version,
        save_type,
        aws_access_key_id,
        aws_secret_access_key,
    )
    history_remote = open_remote(
        historic_path, save_type, aws_access_key_id, aws_secret_access_key
    )

    herbie_save_dir = make_herbie_save_dir(tmp_dir)

    T0 = time.time()

    # %% Determine the model run: the newest available hourly analysis
    latest_run = Herbie_latest(
        model="urma",
        n=URMA_LATEST_SEARCH_CYCLES,
        product="anl",
        verbose=True,
        priority=URMA_SOURCE_PRIORITY,
        save_dir=herbie_save_dir,
    )
    base_time = latest_run.date

    # %% Skip the run if this cycle has already been published
    previous_base_time = read_published_run_time(
        forecast_remote, "URMA_Hist.time.pickle"
    )
    if previous_base_time is not None and previous_base_time >= base_time:
        logger.info("No Update to URMA, ending")
        return
    logger.info("Processing URMA run %s", base_time)

    # %% Download, transform and archive every history hour not archived yet
    for i in range(his_period, -1, -1):
        analysis_time = pd.Timestamp(base_time - pd.Timedelta(hours=i))
        timestamp_str = analysis_time.strftime(HOURLY_STORE_TIMESTAMP_FORMAT)
        hourly_store_name = f"URMA_Hist_{timestamp_str}.zarr"
        if history_store_exists(history_remote, hourly_store_name):
            logger.info("Hourly store exists, skipping: %s", hourly_store_name)
            continue

        logger.info("Downloading URMA historic timestep: %s", timestamp_str)
        download_urma_analysis(analysis_time, herbie_save_dir)

        # Herbie reuses the subset file downloaded above instead of fetching it again
        fh_analysis = Herbie(
            analysis_time,
            model="urma",
            product="anl",
            verbose=False,
            priority=URMA_SOURCE_PRIORITY,
            save_dir=herbie_save_dir,
        )
        xarray_herbie_list = fh_analysis.xarray(URMA_MATCH_STRINGS)

        # cfgrib returns one dataset per level type; merge them into one
        xarray_analysis_merged = xr.merge(xarray_herbie_list, compat="override")
        xarray_analysis_merged = xarray_analysis_merged.assign_coords(
            xarray_herbie_list[0].metpy.parse_cf().coords
        )

        # Validate the analysis time against the requested hour
        grib_analysis_time = pd.Timestamp(xarray_analysis_merged.time.values)
        if grib_analysis_time != analysis_time:
            raise RuntimeError(
                f"URMA analysis time {grib_analysis_time} does not match the "
                f"requested hour {analysis_time}"
            )

        # Derive relative humidity and earth-relative winds
        # relative_humidity_from_specific_humidity returns a dimensionless fraction (0-1)
        rh_2m = relative_humidity_from_specific_humidity(
            pressure=xarray_analysis_merged["sp"] * units.Pa,
            temperature=xarray_analysis_merged["t2m"] * units.degK,
            specific_humidity=xarray_analysis_merged["sh2"] * units("kg/kg"),
        )
        xarray_analysis_merged["rh"] = rh_2m.metpy.dequantify()

        # The Lambert conformal grid stores grid-relative winds
        u_earth, v_earth = earth_relative_wind_components(
            xarray_analysis_merged["u10"], xarray_analysis_merged["v10"]
        )
        xarray_analysis_merged["u10"].data = u_earth
        xarray_analysis_merged["v10"].data = v_earth

        # Replace the time coordinate with a gridded UNIX-time variable, which
        # the merge checks against the hour the store is named for
        model_UNIX_time = xarray_analysis_merged.time.data.astype(
            "datetime64[s]"
        ).astype(int)
        xarray_analysis_merged = xarray_analysis_merged.reset_coords("time", drop=True)
        xarray_analysis_merged["time"] = (
            ("y", "x"),
            np.full(
                (xarray_analysis_merged.sizes["y"], xarray_analysis_merged.sizes["x"]),
                model_UNIX_time,
            ),
        )

        # Specific humidity was only needed for relative humidity
        xarray_analysis_merged = xarray_analysis_merged.drop_vars("sh2")

        # A missing field would shift every later variable in the API's index map
        missing_vars = [
            v for v in hourly_store_vars if v not in xarray_analysis_merged.data_vars
        ]
        if missing_vars:
            raise RuntimeError(
                f"URMA analysis {analysis_time} is missing variables {missing_vars}"
            )
        vars_in = list(hourly_store_vars)

        # Out-of-range values become NaN
        for var in vars_in:
            if var == "time":
                continue
            ds_clip = xarray_analysis_merged[var]
            if np.issubdtype(ds_clip.dtype, np.number):
                mask = (ds_clip >= VALID_DATA_MIN) & (ds_clip <= VALID_DATA_MAX)
                xarray_analysis_merged[var] = ds_clip.where(mask)

        # Stack into the (variable, time, y, x) layout
        xarray_analysis_stack = (
            xarray_analysis_merged[vars_in]
            .to_stacked_array(new_dim="var", sample_dims=["y", "x"])
            .expand_dims("time", axis=1)
            .chunk(
                chunks={"var": -1, "time": 1, "x": process_chunk, "y": process_chunk}
            )
            .transpose("var", "time", "y", "x")
        )
        # Index 0 is the gridded time, which is outside the valid data range
        dask_var_array = mask_invalid_data(xarray_analysis_stack.data, ignoreAxis=[0])

        # Pad to URMA_HOURLY_PAD (a multiple of final_chunk) in process_chunk
        # tiles, avoiding tens of thousands of tiny files in each hourly store.
        dask_var_array = pad_to_chunk_size(dask_var_array, URMA_HOURLY_PAD).rechunk(
            (len(vars_in), 1, process_chunk, process_chunk)
        )

        # Write the hour as a directory-backed Zarr group with one named array
        # per variable; the history merge below reads each variable by name.
        hourly_tmp_zarr_path = hist_process_path + "_URMA_Hist_TMP.zarr"
        zarr_store = zarr.storage.LocalStore(hourly_tmp_zarr_path)
        ds_out = xr.Dataset(
            {
                var: (("step", "y", "x"), dask_var_array[var_index])
                for var_index, var in enumerate(vars_in)
            }
        )
        # One shard per variable, so the merge downloads one object per variable
        ds_out, encoding = shard_whole_variables(
            ds_out,
            {
                var: {
                    "compressors": zarr.codecs.BloscCodec(cname="zstd", clevel=3),
                    "dtype": "float32",
                }
                for var in vars_in
            },
        )
        ds_out.to_zarr(
            zarr_store,
            mode="w",
            write_empty_chunks=True,
            zarr_format=3,
            encoding=encoding,
        )
        close_store(zarr_store)

        publish_history_store(hourly_tmp_zarr_path, history_remote, hourly_store_name)

    # %% The hours and stores of this run
    # Every hour was stored above, so a missing one means it was lost. The API
    # reads the hourly rows by position, so skipping it would shift every later
    # hour; open_history_store fails instead.
    hourly_times = [
        pd.Timestamp(base_time - pd.Timedelta(hours=i))
        for i in range(his_period, -1, -1)
    ]
    hourly_store_names = [
        "URMA_Hist_" + hourly_time.strftime(HOURLY_STORE_TIMESTAMP_FORMAT) + ".zarr"
        for hourly_time in hourly_times
    ]
    hourly_times_unix = np.asarray(
        [hourly_time.timestamp() for hourly_time in hourly_times], dtype="int64"
    )

    # %% Reuse the previous published store for the hours it already holds
    # The published store is this run's stack one hour (or a few) earlier, already
    # rounded, so only the hours it lacks are read from the hourly stores. Rounding
    # a rounded value changes nothing, so the result is the same as a full merge.
    # Anything unexpected about the previous store means a full merge instead.
    previous_store = open_previous_published_store(
        forecast_remote, historic_process_dir + "/Previous"
    )
    new_hours = len(hourly_times)
    if previous_store is not None:
        previous_times = np.asarray(previous_store.attrs.get("time", []), dtype="int64")
        overlap = np.flatnonzero(previous_times == hourly_times_unix[0])
        if (
            previous_store.attrs.get("variables") == list(zarr_vars)
            and len(previous_times) == len(hourly_times_unix)
            and previous_store.shape[0] == len(zarr_vars)
            and len(overlap) == 1
            and overlap[0] > 0
            and np.array_equal(
                previous_times[overlap[0] :], hourly_times_unix[: -overlap[0]]
            )
        ):
            new_hours = int(overlap[0])
        else:
            previous_store = None
    reused_hours = len(hourly_times) - new_hours
    logger.info(
        "Reusing %d hours of the previous published store, merging %d hourly stores",
        reused_hours,
        new_hours,
    )

    hourly_stores = open_history_arrays(
        history_remote,
        hourly_store_names[reused_hours:],
        hourly_store_vars,
        historic_process_dir + "/History",
    )

    # %% Validate each stored analysis time against its hour
    # Read one scalar from each store instead of constructing spatial Dask graphs
    # merely to extract their timestamps. The stored time is float32 (rounded by
    # up to a minute at current epochs), so it is compared in float32 and the
    # final store's times are the exact hours.
    stored_times = map_history_stores(
        lambda store: store["time"][0, 0, 0], hourly_stores
    )
    for name, stored_time, expected_time in zip(
        hourly_store_names[reused_hours:],
        stored_times,
        hourly_times_unix[reused_hours:],
        strict=True,
    ):
        if stored_time != np.float32(expected_time):
            raise RuntimeError(
                f"{name} holds time {stored_time}, expected {expected_time}"
            )

    # %% Stack the hours into the (variable, time, y, x) layout
    ny, nx = hourly_stores[0][zarr_vars[0]].shape[-2:]
    if previous_store is not None and previous_store.shape[2:] != (ny, nx):
        raise RuntimeError(
            f"Previous URMA store is {previous_store.shape[2:]}, expected {(ny, nx)}"
        )
    # A full merge reads history chunks; a reused store is read a shard at a time
    tile_size = process_chunk if previous_store is None else FINAL_SHARD_SIZES["URMA"]
    process_chunks = da.core.normalize_chunks(
        (len(zarr_vars), len(hourly_times), tile_size, tile_size),
        shape=(len(zarr_vars), len(hourly_times), ny, nx),
    )

    def read_tile(block_info=None):
        """Every variable and hour of one tile: the reused hours from the previous
        store, the rest straight from the hourly stores."""
        _, _, rows, columns = block_info[None]["array-location"]
        y, x = slice(*rows), slice(*columns)
        tile = np.empty(block_info[None]["chunk-shape"], dtype="float32")
        if previous_store is not None:
            tile[:, :reused_hours] = previous_store[:, new_hours:, y, x]
        for var_index, dask_var in enumerate(zarr_vars):
            for hour, hourly_store in enumerate(hourly_stores, start=reused_hours):
                tile[var_index, hour] = hourly_store[dask_var][0, y, x]
        return tile

    # %% Write the final store
    # One pass: each task reads one tile and the final shards are cut from it, so
    # nothing is written to disk in between. Memory is a tile or two per thread.
    write_final_zarr(
        da.map_blocks(read_tile, chunks=process_chunks, dtype="float32"),
        historic_process_dir + "/URMA_Hist.zarr",
        final_chunk,
        FINAL_SHARD_SIZES["URMA"],
        min(zarr_store_workers, URMA_MERGE_WORKERS),
        zarr_vars,
        times=hourly_times_unix,
    )
    logger.info("Final URMA store written")

    # %% Publish the store, then the run time the API uses to detect it
    publish_ingest_run(
        ["URMA_Hist.zarr"],
        base_time,
        "URMA_Hist.time.pickle",
        process_dir=historic_process_dir,
        remote=forecast_remote,
    )

    # %% Clean up
    shutil.rmtree(historic_process_dir)
    logger.info("URMA run %s published in %.1f s", base_time, time.time() - T0)


if __name__ == "__main__":
    main()
