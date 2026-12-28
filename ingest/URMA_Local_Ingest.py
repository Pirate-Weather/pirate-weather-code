"""URMA analysis ingest with short-term history.

Downloads hourly URMA analyses (2.5 km CONUS Lambert conformal grid, one analysis
per hour, published several hours after its valid time) for 2 m temperature,
dew point and specific humidity, 10 m wind and gust, surface pressure,
visibility and total cloud cover. Each hour is transformed like RTMA-RU
(derived 2 m relative humidity, earth-relative winds) and archived as its own
``URMA_Hist_<time>.zarr``. ``URMA_Hist.zarr`` holds the last
``HISTORY_PERIODS["URMA"]`` hours up to the newest analysis and is published with
``URMA_Hist.time.pickle``. Most runs build it from the store published before,
adding the new hours; the first run on a new UTC day of analyses, and any run
that cannot trust the previous store, merges every hourly store instead.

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
    KEEPBITS,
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
# Tiles merged at once. In a full merge each holds every variable and hour of
# 200 x 200 cells (410 MB); rolling the previous store forward uses one shard.
URMA_MERGE_WORKERS = 4
# The previous published store is reused only this many hours back. A longer gap
# means runs were missed, and a full merge is the safer way to catch up.
URMA_MAX_ROLL_HOURS = 6
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400
# What rolling the previous store forward can raise when its data is at fault: a
# failed transfer, a missing shard, or one that does not decode. Each means "merge
# every hourly store", never a failed run. A KeyError or TypeError there would be
# a mistake in this code, so it is left to fail the run.
ROLL_FORWARD_ERRORS = (
    OSError,
    obstore.exceptions.BaseError,
    RuntimeError,
    ValueError,
)
# Reading its pointer and attributes can also meet JSON of an unexpected shape.
PREVIOUS_STORE_ERRORS = (*ROLL_FORWARD_ERRORS, KeyError, TypeError, IndexError)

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
    """Open the store URMA_Hist.current.json points at, with only its metadata
    downloaded so far.

    Returns ``(array, store name, None)``, or ``(None, None, reason)`` when there
    is no published store (first run, new ingest version) or its metadata cannot
    be read. Publishing keeps the version before the current one, and URMA runs
    never overlap, so the store cannot be deleted while this run reads it.
    """
    try:
        pointer = json.loads(
            bytes(obstore.get(forecast_remote, "URMA_Hist.current.json").bytes())
        )
        store_name = pointer["store"]
        metadata = obstore.get(forecast_remote, f"{store_name}/zarr.json").bytes()
        local_path = os.path.join(local_dir, store_name)
        os.makedirs(local_path, exist_ok=True)
        with open(os.path.join(local_path, "zarr.json"), "wb") as metadata_file:
            metadata_file.write(metadata)
        array = zarr.open_array(
            zarr.storage.LocalStore(local_path, read_only=True), mode="r"
        )
    except PREVIOUS_STORE_ERRORS as exc:
        return None, None, f"no readable previous store ({exc})"
    return array, store_name, None


def reusable_hours(
    previous_store, hourly_times_unix: np.ndarray, archived_this_run: list[float]
) -> tuple[int, str]:
    """How many leading hours of this run the previous published store can supply.

    Returns ``(hours, reason)``; 0 hours means a full merge from the hourly
    stores. The previous store is this run's stack a few hours earlier, already
    rounded, and rounding a rounded value changes nothing, so reusing it gives
    the same store as a full merge. It is reused only when it is exactly what
    this code would have written, and never across a UTC midnight of analysis
    hours: the first run whose newest analysis is on a new UTC day (about 07 UTC,
    as URMA arrives 7 h late) merges every hourly store again, so a wrong value
    in a published store is not carried for the 12 days it would otherwise take
    to age out. That rule needs no record of the last rebuild. A run that is
    skipped, fails or finds nothing new publishes nothing, so the next run still
    sees a store that ends on the day before and rebuilds.
    """
    final_chunk = FINAL_CHUNK_SIZES["URMA"]
    shard = FINAL_SHARD_SIZES["URMA"]
    hours = len(hourly_times_unix)
    if previous_store.shape[:2] != (len(zarr_vars), hours):
        return 0, f"previous store is {previous_store.shape}"
    if (
        previous_store.dtype != np.dtype("float32")
        or previous_store.chunks != (len(zarr_vars), hours, final_chunk, final_chunk)
        or previous_store.shards != (len(zarr_vars), hours, shard, shard)
    ):
        return 0, "previous store has a different dtype, chunk or shard layout"
    if previous_store.attrs.get("variables") != list(zarr_vars):
        return 0, "previous store holds different variables"
    if previous_store.attrs.get("keepbits") != [KEEPBITS[var] for var in zarr_vars]:
        return 0, "previous store was rounded to a different precision"

    previous_times = np.asarray(previous_store.attrs.get("time", []))
    if len(previous_times) != hours:
        return 0, "previous store has a different number of times"
    hours_behind = int((hourly_times_unix[-1] - previous_times[-1]) // SECONDS_PER_HOUR)
    if not 1 <= hours_behind <= URMA_MAX_ROLL_HOURS:
        return 0, f"previous store is {hours_behind} h behind"
    if not np.array_equal(
        previous_times[hours_behind:], hourly_times_unix[:-hours_behind]
    ):
        return 0, "previous store's hours do not line up with this run's"
    if (
        previous_times[-1] // SECONDS_PER_DAY
        != hourly_times_unix[-1] // SECONDS_PER_DAY
    ):
        return 0, "first analysis hour of a UTC day rebuilds from the hourly stores"
    # An hour this run archived that the previous store already covers was
    # missing from the archive and has just been rebuilt: take the rebuilt hour.
    if any(hour < hourly_times_unix[-hours_behind] for hour in archived_this_run):
        return 0, "an hour the previous store covers was archived again by this run"
    return hours - hours_behind, f"previous store is {hours_behind} h behind"


def missing_shards(previous_store, local_path: str) -> list[str]:
    """Shard files of the previous store that were not downloaded.

    zarr reads a missing shard as its fill value, 0.0, without an error, which
    would publish 0 K for that block. A shard is only left out when every value
    in it is exactly 0.0, which URMA's temperature and pressure rule out, so
    every shard of the grid must be there.
    """
    shard_counts = [
        -(-size // shard)
        for size, shard in zip(previous_store.shape, previous_store.shards, strict=True)
    ]
    return [
        key
        for key in (
            "c/" + "/".join(str(index) for index in indices)
            for indices in np.ndindex(*shard_counts)
        )
        if not os.path.isfile(os.path.join(local_path, key))
    ]


def write_merged_store(
    store_path: str,
    previous_store,
    hourly_stores: list,
    hourly_times_unix: np.ndarray,
    zarr_store_workers: int,
) -> None:
    """Write the final store: the hours ``previous_store`` holds (none when it is
    None), then one hour from each of ``hourly_stores``."""
    reused_hours = len(hourly_times_unix) - len(hourly_stores)
    ny, nx = hourly_stores[0][zarr_vars[0]].shape[-2:]
    if previous_store is not None and previous_store.shape[2:] != (ny, nx):
        raise ValueError(
            f"Previous URMA store grid {previous_store.shape[2:]} is not {(ny, nx)}"
        )
    # A full merge reads the hourly stores' 200-cell chunks. A reused store is
    # read a shard at a time, so a task holds 100 MB instead of 410 MB.
    tile_size = (
        CHUNK_SIZES["URMA"] if previous_store is None else FINAL_SHARD_SIZES["URMA"]
    )
    process_chunks = da.core.normalize_chunks(
        (len(zarr_vars), len(hourly_times_unix), tile_size, tile_size),
        shape=(len(zarr_vars), len(hourly_times_unix), ny, nx),
    )

    def read_tile(block_info=None):
        """Every variable and hour of one tile: the reused hours from the previous
        store, the rest straight from the hourly stores."""
        _, _, rows, columns = block_info[None]["array-location"]
        y, x = slice(*rows), slice(*columns)
        tile = np.empty(block_info[None]["chunk-shape"], dtype="float32")
        if previous_store is not None:
            tile[:, :reused_hours] = previous_store[:, -reused_hours:, y, x]
        for var_index, dask_var in enumerate(zarr_vars):
            for hour, hourly_store in enumerate(hourly_stores, start=reused_hours):
                tile[var_index, hour] = hourly_store[dask_var][0, y, x]
        return tile

    # One pass: each task reads one tile and the final shards are cut from it, so
    # nothing is written to disk in between. Memory is a tile or two per thread.
    write_final_zarr(
        da.map_blocks(read_tile, chunks=process_chunks, dtype="float32"),
        store_path,
        FINAL_CHUNK_SIZES["URMA"],
        FINAL_SHARD_SIZES["URMA"],
        min(zarr_store_workers, URMA_MERGE_WORKERS),
        zarr_vars,
        times=hourly_times_unix,
        # Lets the next run see that this store was rounded as it would round it
        extra_attributes={"keepbits": [KEEPBITS[var] for var in zarr_vars]},
    )


def merge_hourly_stores(
    history_remote,
    hourly_store_names: list[str],
    hourly_times_unix: np.ndarray,
    previous_store,
    store_path: str,
    zarr_store_workers: int,
) -> None:
    """Download the named hourly stores (the last hours of the run), check each
    holds its hour, and write the final store from them and ``previous_store``.

    Every hour was stored before the merge, so a missing one means it was lost.
    The API reads the hourly rows by position, so skipping it would shift every
    later hour; open_history_store fails instead.
    """
    hourly_stores = open_history_arrays(
        history_remote,
        hourly_store_names,
        hourly_store_vars,
        historic_process_dir + "/History",
    )
    # Every store must hold one step on the same grid. The merge cuts its tiles from
    # the first store's grid and reads step 0, so any other shape would be cropped
    # without an error. If this stops a roll, the full merge checks every hour again.
    ny, nx = hourly_stores[0][zarr_vars[0]].shape[-2:]
    for name, hourly_store in zip(hourly_store_names, hourly_stores, strict=True):
        wrong_shapes = {
            var: hourly_store[var].shape
            for var in hourly_store_vars
            if hourly_store[var].shape != (1, ny, nx)
        }
        if wrong_shapes:
            raise RuntimeError(
                f"{name} holds shapes {wrong_shapes}, expected {(1, ny, nx)} as in "
                f"{hourly_store_names[0]}"
            )
    # Read one scalar from each store instead of constructing spatial Dask graphs
    # merely to extract their timestamps. The stored time is float32 (rounded by
    # up to a minute at current epochs), so it is compared in float32 and the
    # final store's times are the exact hours.
    stored_times = map_history_stores(
        lambda store: store["time"][0, 0, 0], hourly_stores
    )
    for name, stored_time, expected_time in zip(
        hourly_store_names,
        stored_times,
        hourly_times_unix[-len(hourly_stores) :],
        strict=True,
    ):
        if stored_time != np.float32(expected_time):
            raise RuntimeError(
                f"{name} holds time {stored_time}, expected {expected_time}"
            )
    write_merged_store(
        store_path, previous_store, hourly_stores, hourly_times_unix, zarr_store_workers
    )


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
    archived_this_run = []
    for i in range(his_period, -1, -1):
        analysis_time = pd.Timestamp(base_time - pd.Timedelta(hours=i))
        timestamp_str = analysis_time.strftime(HOURLY_STORE_TIMESTAMP_FORMAT)
        hourly_store_name = f"URMA_Hist_{timestamp_str}.zarr"
        if history_store_exists(history_remote, hourly_store_name):
            logger.info("Hourly store exists, skipping: %s", hourly_store_name)
            continue

        logger.info("Downloading URMA historic timestep: %s", timestamp_str)
        archived_this_run.append(analysis_time.timestamp())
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

    # %% The hours and hourly stores of this run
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
    # Only the previous store's metadata is fetched to decide; its 5.8 GB of
    # shards are downloaded when they will be used.
    previous_dir = historic_process_dir + "/Previous"
    previous_store, previous_name, reason = open_previous_published_store(
        forecast_remote, previous_dir
    )
    reused_hours = 0
    if previous_store is not None:
        try:
            reused_hours, reason = reusable_hours(
                previous_store, hourly_times_unix, archived_this_run
            )
        except PREVIOUS_STORE_ERRORS as exc:
            reason = f"previous store could not be checked ({exc})"

    final_store_path = historic_process_dir + "/URMA_Hist.zarr"
    if reused_hours:
        logger.info(
            "Rolling the previous published store forward (%s): reusing %d hours",
            reason,
            reused_hours,
        )
        # Written under its own name and moved into place once complete: when a
        # tile fails, dask returns while other threads are still writing, and
        # their late shards must not land in the store the full merge writes.
        rolled_store_path = historic_process_dir + "/URMA_Hist_rolled.zarr"
        try:
            previous_path = download_history_stores(
                forecast_remote, [previous_name], previous_dir
            )[0]
            missing = missing_shards(previous_store, previous_path)
            if missing:
                raise RuntimeError(
                    f"{len(missing)} shards of the previous store are missing, "
                    f"first {missing[0]}"
                )
            merge_hourly_stores(
                history_remote,
                hourly_store_names[reused_hours:],
                hourly_times_unix,
                previous_store,
                rolled_store_path,
                zarr_store_workers,
            )
            os.rename(rolled_store_path, final_store_path)
        except ROLL_FORWARD_ERRORS:
            # A previous store that cannot be read back (a damaged or missing
            # shard) must not fail every run until the daily rebuild.
            logger.exception("Rolling forward failed; merging every hourly store")
            reused_hours = 0
            # Frees 12 GB of scratch for the merge. Late threads of the roll may
            # still write to the rolled store, which nothing reads from here on.
            shutil.rmtree(previous_dir, ignore_errors=True)
            shutil.rmtree(rolled_store_path, ignore_errors=True)
    else:
        logger.info("Full merge of the hourly stores: %s", reason)
    if not reused_hours:
        merge_hourly_stores(
            history_remote,
            hourly_store_names,
            hourly_times_unix,
            None,
            final_store_path,
            zarr_store_workers,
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
    # After a failed roll its threads may still be writing; the next run starts
    # by emptying this directory anyway.
    shutil.rmtree(historic_process_dir, ignore_errors=True)
    logger.info("URMA run %s published in %.1f s", base_time, time.time() - T0)


if __name__ == "__main__":
    main()
