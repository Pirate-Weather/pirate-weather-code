# %% Script to contain the helper functions as part of the data ingest for Pirate Weather
# Alexander Rey. July 2025

import logging
import os
import pickle
import re
import resource
import shlex
import shutil
import subprocess
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

import cartopy.crs as ccrs
import dask.array as da
import numpy as np
import requests
import xarray as xr

# Import atmospheric calculation constants
from API.constants.shared_const import (
    ENSEMBLE_MEMBER_COUNTS,
    MEMBER_MASK_BITS_PER_WORD,
    MISSING_DATA,
    REFC_THRESHOLD,
    member_mask_var_names,
)

# Logging
logger = logging.getLogger(__name__)

# Shared ingest constants
# Processing tile edge, in grid cells. A tile should split into whole final shards
# (FINAL_SHARD_SIZES): otherwise a shard straddles tiles, and each tile stays in
# memory until its neighbours are written. NBM at 4 threads: 9.2 GB with 200-cell
# tiles and 99-cell shards, 3.8 GB with 198, same store, same time (measured).
CHUNK_SIZES = {
    "NBM": 198,
    "HRRR": 200,
    "HRRR_6H": 200,
    "RRFS": 200,
    "RRFS_6H": 200,
    "RRFS_NA": 200,
    "RRFS_NA_6H": 200,
    "GFS": 96,
    "GEFS": 198,
    "ECMWF": 198,
    "ECMWF_IFS": 198,
    "NBM_Fire": 200,
    "RTMA": 200,
    "DWD": 200,
    "HRDPS": 200,
    "RDPS": 200,
    "REPS": 200,
    "GDPS": 150,
    "GEPS": 200,
    # RDAQA tiles split into whole 100-cell final shards
    "RDAQA": 200,
    "RAQDPS": 250,
    "SILAM": 200,
    "URMA": 200,
    # One final shard: a CFS tile is interpolated to 4,411 hourly steps in
    # memory (13 x 4,411 x 24 x 24 float32 = 132 MB per task)
    "CFS": 24,
}

# Inner chunk edge, in grid cells, of each final store. One chunk holds every
# variable and time step, so a point forecast is a single chunk read.
FINAL_CHUNK_SIZES = {
    "NBM": 3,
    "HRRR": 5,
    "HRRR_6H": 5,
    "RRFS": 5,
    "RRFS_6H": 5,
    # The NA 2D fields are on a 13 km grid (1127 x 683, smaller than CONUS), so
    # the regional 5-cell chunk keeps a point read to one small chunk
    "RRFS_NA": 5,
    "RRFS_NA_6H": 5,
    "SubH": 5,
    "RRFS_SubH": 5,
    # Global 0.04 deg radar composite (LibreWXR nowcast): one variable and ~10
    # steps, so a 25-cell chunk is still under 1 KB compressed (far below an
    # HRRR chunk) while the 1.6 M chunks a 5-cell layout needs took 530 s to
    # write per 10-minute cycle against 36 s with 25 (measured, 2026-11)
    "LibreWXR": 25,
    "GFS": 3,
    "GEFS": 3,
    "ECMWF": 3,
    "RTMA": 25,
    # Hourly RTMA keeps 48 rows; small tiles keep a point read to one small chunk
    "RTMA_HOURLY": 5,
    "DWD": 5,
    # These divide evenly into the Canadian weather ingests' 200-cell processing tiles.
    "HRDPS": 5,
    "REPS": 5,
    "GDPS": 5,
    "GEPS": 5,
    # A request decodes the whole chunk for one cell (RDAQA) or a 3 x 3 square
    # (RAQDPS, up to four chunks). At 25 cells that was 0.9 and 0.6 MB a request,
    # more than any weather model; 5 cells reads in a fifth of the time for 9%
    # (30 MB) more disk.
    "RAQDPS": 5,
    "RDAQA": 5,
    "SILAM": 5,
    # Same layout as the other models; with ~283 hours one chunk is 283 KB
    "URMA": 5,
    # T126 Gaussian grid (~0.94 deg), time-chunked (FINAL_TIME_CHUNKS)
    "CFS": 3,
    # The alert grids are string arrays of (y, x)
    "ALERTS": 10,
}

# Shard edge, in grid cells, of each final store: a multiple of its chunk size.
# A shard is one file holding many chunks plus an index, so a store is a few
# hundred files instead of 10^5 (HRRR: 199 instead of 76,321), which makes
# publishing and syncing take seconds. With tensorstore reading, 100x100 shards
# served 5-6x the requests of the unsharded zarr-python setup
# (Notes/STORAGE_AND_READ_BENCHMARKS.md). Dask builds a whole shard in memory
# per write task, so stores with many variables x times use smaller shards to
# keep a shard under ~150 MB uncompressed (GFS, 28 x 528 steps, is ~590 MB at
# 100x100). Sizes in the comments are uncompressed MB per shard.
FINAL_SHARD_SIZES = {
    "HRRR": 100,  # 14
    "HRRR_6H": 100,  # 25
    "SubH": 100,  # 14
    "RRFS": 100,  # 15
    "RRFS_6H": 100,  # 55
    "RRFS_NA": 100,  # 15
    "RRFS_NA_6H": 100,  # 55
    "RRFS_SubH": 100,  # 13
    "LibreWXR": 100,  # < 1 (10 steps x 1 variable)
    "HRDPS": 100,  # 35
    "REPS": 100,  # 33
    "GEPS": 100,  # 114
    "RTMA": 100,  # RTMA-RU, < 1
    "RTMA_HOURLY": 100,  # 21
    "RAQDPS": 100,  # 18
    "RDAQA": 100,  # 10 (5 x 49 hours)
    "DWD": 100,  # 115
    "SILAM": 100,  # 78
    "URMA": 100,  # 113
    "GDPS": 75,  # 113 (202 at 100)
    "GEFS": 99,  # 75 (also AIGEFS)
    "ECMWF": 99,  # 180 with the 3 member-mask words (also ECMWF_AIFS, 131)
    "NBM": 99,  # 151
    "GFS": 48,  # 136 (also AIGFS, which would fit 99 but shares GFS's chunk keys)
    "CFS": 24,  # 72 per time shard (13 variables x 2400 h)
    "ALERTS": 100,
}

# Stores whose time axis is chunked, as (inner chunk, shard) lengths in time
# steps (hours). Every other store keeps all its times in one chunk, so a point
# forecast is one chunk read. CFS holds 4,411 hourly steps (6 months), while a
# future-day request needs ~24-30 of them, so one all-times chunk would be read
# and decompressed ~150x over; it is read with zarr_read_window instead.
FINAL_TIME_CHUNKS = {
    "CFS": (240, 2400),
}

# Mantissa bits kept per stored variable (float32 has 23). Bitround's error is at
# most value * 2^-(bits + 1), so each type keeps the fewest bits that hold the
# error at its typical maximum within twice its output step (e.g. 0.2 K for
# temperatures shown to 0.1); wind, gust and humidity are one bit coarser still.
# On HRRR this made the store 42% smaller than rounding to 5 decimals, with no
# change in point-read time. Coded fields stay exact.
_TEMPERATURE_BITS = 10  # 0.1 C step, to 330 K
_PRESSURE_BITS = 12  # 0.1 hPa step, to 1080 hPa
_WIND_BITS = 7  # 0.1 m/s step, to 60 m/s
_DIRECTION_BITS = 7  # 1 degree step
_VISIBILITY_BITS = 7  # 0.1 km step, to 50 km
_HUMIDITY_BITS = 4  # 1 % step
_FRACTION_BITS = 5  # cloud cover, probabilities, precipitation-type flags: 1 % step
_PRECIPITATION_BITS = 11  # 0.01 mm (or mm/h) step, to 50
_AIR_QUALITY_BITS = 11  # 0.1 ug/m3 step, to 500
EXACT_BITS = 23
KEEPBITS = {
    "PTYPE_surface": EXACT_BITS,
    "ptype": EXACT_BITS,
    # Member bitmask words are integers: a dropped bit is a dropped member
    **dict.fromkeys(
        member_mask_var_names(max(ENSEMBLE_MEMBER_COUNTS.values())), EXACT_BITS
    ),
    "PWTHER_surfaceMreserved": EXACT_BITS,
    **dict.fromkeys(
        ("TMP_2maboveground", "DPT_2maboveground", "APTMP_2maboveground", "t2m", "d2m"),
        _TEMPERATURE_BITS,
    ),
    **dict.fromkeys(
        (
            "MSLMA_meansealevel",
            "MSLET_meansealevel",
            "PRMSL_meansealevel",
            "PRES_meansealevel",
            "PRES_surface",
            "PRES_station",
            "msl",
            "sp",
        ),
        _PRESSURE_BITS,
    ),
    **dict.fromkeys(
        (
            "UGRD_10maboveground",
            "VGRD_10maboveground",
            "WIND_10maboveground",
            "u10",
            "v10",
            "GUST_surface",
            "GUST_10maboveground",
            "i10fg",
        ),
        _WIND_BITS,
    ),
    **dict.fromkeys(("WDIR_10maboveground", "Storm_Direction"), _DIRECTION_BITS),
    **dict.fromkeys(("VIS_surface", "vis"), _VISIBILITY_BITS),
    **dict.fromkeys(("RH_2maboveground", "rh"), _HUMIDITY_BITS),
    "SPFH_2maboveground": 5,  # 2 % relative
    **dict.fromkeys(
        (
            "CSNOW_surface",
            "CICEP_surface",
            "CFRZR_surface",
            "CRAIN_surface",
            "CSNOW_Prob",
            "CICEP_Prob",
            "CFRZR_Prob",
            "CRAIN_Prob",
            # GEPS/REPS type votes: k / 21 stays distinct, and equal counts round
            # alike; the API rounds them back to member counts
            "AFRAIN_Prob",
            "AICEP_Prob",
            "ARAIN_Prob",
            "ASNOW_Prob",
            "TCDC_entireatmosphere",
            "TCDC_entireatmosphere_consideredasasinglelayer_",
            "TCDC_surface",
            "tcc",
            "Precipitation_Prob",
            "PPROB",
            "PTYPE_prob_GE_1_LT_2_prob_fcst_1_1_surface",
            "PTYPE_prob_GE_3_LT_4_prob_fcst_1_1_surface",
            "PTYPE_prob_GE_5_LT_7_prob_fcst_1_1_surface",
            "PTYPE_prob_GE_8_LT_9_prob_fcst_1_1_surface",
        ),
        _FRACTION_BITS,
    ),
    **dict.fromkeys(
        (
            "PRATE_surface",
            "APCP_surface",
            "tprate",
            "tp",
            "APCP_Mean",
            "APCP_StdDev",
            "PACCUM",
            "AFRAIN_Mean",
            "AICEP_Mean",
            "ARAIN_Mean",
            "ASNOW_Mean",
        ),
        _PRECIPITATION_BITS,
    ),
    **dict.fromkeys(
        (
            "MASSDEN_8maboveground",
            "cnc_PM2_5",
            "cnc_PM10",
            "cnc_O3",
            "cnc_NO2",
            "cnc_SO2",
            "cnc_CO",
            # SILAM fire PM column (ug/m2), never output; only feeds the fallback
            # smoke estimate, where 11 bits keep the derived smoke within 0.07 %.
            "PM_FRP_column",
            "PM2.5",
            "PM10",
            "NO2",
            "O3",
            "SO2",
        ),
        _AIR_QUALITY_BITS,
    ),
    "DSWRF_surface": 9,  # 1 W/m2 step, to 1200
    "UVI_surface": 6,  # 0.1 step, to 15
    "DUVB_surface": 6,
    "TOZNE_entireatmosphere_consideredasasinglelayer_": 7,  # 1 DU step, to 500
    "TCIOZ_surface": 7,
    "CAPE_surface": 11,  # 1 J/kg step, to 5000
    "CIN_surface": 7,  # 1 J/kg step, to 500
    "N4LFTX_surface": 3,  # lifted index, 1 K step, to 20
    "N4LFTX_500mb": 3,
    "LFTX_500mb": 3,
    "LFTX_500M1000mb": 3,
    "KX_surface": 4,  # 1 K step, to 50
    "REFD_1000maboveground": 8,  # 0.1 dBZ step, to 75
    "REFC_entireatmosphere": 8,
    "REFC_composite": 8,  # LibreWXR radar composite, same step as HRRR
    # LibreWXR nearest lightning strike (m, to 300 km, +inf beyond): ~150 m at
    # 300 km, finer than the 0.04 degree cell the distance is measured from
    "Lightning_Distance": 11,
    "Lightning_Direction": _DIRECTION_BITS,
    "Lightning_Count": EXACT_BITS,  # integer strike count
    # SILAM boundary layer height (m), intermediate only: the smoke divisor, which
    # only varies for 667 < BLH < 2000 m. Error <= 1 m to 4000 m.
    "BLH": 10,
    # GFS, stored in metres and uncapped (storm_proc max_distance_m=None). Error
    # ~1 km at 5000 km, 4 km at 20,000 km; it is the distance to the nearest
    # 0.25 degree wet cell, so finer steps would be nominal.
    "Storm_Distance": 11,
    "VVEL_500mb": 8,  # Pa/s, 0.01 step to 16 Pa/s, 0.03 at the +/-30 clip
}

FORECAST_LEAD_RANGES = {
    "GFS_1": list(range(1, 121)),
    "GFS_2": list(range(123, 241, 3)),
    "GEFS": list(range(3, 241, 3)),
    "GDPS_1": list(range(1, 84, 1)),
    "GDPS_2": list(range(84, 241, 3)),
    "NBM_FIRE": list(range(6, 192, 6)),
    "HRRR_1H": list(range(1, 19)),
    "HRRR_6H": list(range(18, 49)),
    "RRFS_1H": list(range(1, 19)),
    "RRFS_6H": list(range(18, 84)),
    "RRFS_NA_1H": list(range(1, 19)),
    "RRFS_NA_6H": list(range(18, 84)),
    "ECMWF_AIFS": list(range(6, 241, 6)),
    "ECMWF_IFS_1": list(range(3, 144, 3)),
    "ECMWF_IFS_2": list(range(144, 241, 6)),
    "AIGFS": list(range(6, 241, 6)),
    "AIGEFS": list(range(6, 241, 6)),
    "HRDPS": list(range(1, 49)),
    "RDPS": list(range(1, 85)),
    "REPS": list(range(3, 73, 3)),
    "GEPS": [*range(3, 193, 3), *range(198, 241, 6)],
}

# Radius, in km, used for DWD model nearest-neighbor selection
DWD_RADIUS = 50

VALID_DATA_MIN = -100
VALID_DATA_MAX = 120000

# Cached CMC GRIB downloads older than this are pruned at the start of a run.
# REPS history reuses files from cycles up to ~48 h old, so keep a margin.
DOWNLOAD_CACHE_MAX_AGE_HOURS = 72


def deaccumulate_to_hourly_rate(
    values: da.Array | np.ndarray,
    forecast_hours: Iterable[float],
    time_axis: int = 0,
) -> da.Array:
    """Convert run-total accumulations to nonnegative hourly rates."""
    forecast_hours = np.asarray(tuple(forecast_hours), dtype="float64")
    if forecast_hours.ndim != 1 or len(forecast_hours) == 0:
        raise ValueError("forecast_hours must be a nonempty one-dimensional sequence.")

    interval_hours = np.diff(np.insert(forecast_hours, 0, 0.0))
    if not np.all(np.isfinite(interval_hours)) or np.any(interval_hours <= 0):
        raise ValueError(
            "forecast_hours must be finite, positive, and strictly increasing."
        )

    accumulated = da.asarray(values)
    normalized_time_axis = time_axis % accumulated.ndim
    if accumulated.shape[normalized_time_axis] != len(forecast_hours):
        raise ValueError(
            "values time-axis length must match the number of forecast hours."
        )

    broadcast_shape = [1] * accumulated.ndim
    broadcast_shape[normalized_time_axis] = len(interval_hours)
    increments = da.diff(accumulated, axis=normalized_time_axis, prepend=0)
    hourly_rate = increments / interval_hours.reshape(broadcast_shape)
    return da.maximum(hourly_rate, 0)


def deaccumulate_energy_to_flux(
    values: da.Array | np.ndarray,
    times: np.ndarray,
    time_axis: int = 0,
) -> da.Array:
    """Convert accumulated energy into nonnegative interval-average flux.

    The first accumulation interval is assumed to have the same duration as
    the first interval represented in ``times``. This matches forecast series
    that begin at their first positive lead time.
    """
    times = np.asarray(times)
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional.")
    if len(times) < 2:
        raise ValueError("At least two times are required for de-accumulation.")

    time_deltas_seconds = (np.diff(times) / np.timedelta64(1, "s")).astype("float64")
    if not np.all(np.isfinite(time_deltas_seconds)) or np.any(time_deltas_seconds <= 0):
        raise ValueError("times must be finite and strictly increasing.")

    interval_seconds = np.insert(time_deltas_seconds, 0, time_deltas_seconds[0])
    accumulated = da.asarray(values)
    normalized_time_axis = time_axis % accumulated.ndim
    if accumulated.shape[normalized_time_axis] != len(times):
        raise ValueError(
            "values time-axis length must match the number of entries in times."
        )

    broadcast_shape = [1] * accumulated.ndim
    broadcast_shape[normalized_time_axis] = len(interval_seconds)
    increments = da.diff(accumulated, axis=normalized_time_axis, prepend=0)
    flux = increments / interval_seconds.reshape(broadcast_shape)
    return da.maximum(flux, 0)


def run_command(command: str, encoding: str = "utf-8") -> subprocess.CompletedProcess:
    """Execute a command string without shell=True, including a single pipe."""
    command = command.strip()
    if not command:
        raise ValueError("Cannot execute an empty command string")

    if "|" not in command:
        return subprocess.run(
            shlex.split(command),
            capture_output=True,
            encoding=encoding,
            check=False,
        )

    left, right = command.split("|", maxsplit=1)
    left_args = shlex.split(left)
    right_args = shlex.split(right)
    if not left_args or not right_args:
        raise ValueError(f"Invalid piped command: {command!r}")

    left_proc = subprocess.Popen(
        left_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        result = subprocess.run(
            right_args,
            stdin=left_proc.stdout,
            capture_output=True,
            encoding=encoding,
            check=False,
        )
    finally:
        if left_proc.stdout is not None:
            left_proc.stdout.close()

    _, left_stderr = left_proc.communicate()
    if left_proc.returncode not in (0, None):
        left_err_text = left_stderr.decode(encoding, errors="replace")
        combined_stderr = left_err_text
        if result.stderr:
            combined_stderr = f"{combined_stderr}\n{result.stderr}"
        return subprocess.CompletedProcess(
            args=result.args,
            returncode=left_proc.returncode,
            stdout=result.stdout,
            stderr=combined_stderr,
        )

    return result


def tune_nofile_limit(target: int = 65535) -> None:
    """Increase soft nofile limit when possible to avoid zarr write exhaustion."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY:
            new_soft = max(soft, target)
        else:
            new_soft = min(max(soft, target), hard)
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            logger.info("Raised nofile soft limit from %s to %s", soft, new_soft)
    except (ValueError, OSError) as exc:
        logger.warning("Unable to tune nofile limit: %s", exc)


def positive_int_env(name: str, default: int) -> int:
    """Read an integer env var and fall back to a safe positive default."""
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s", name, raw, default)
        return default
    if value < 1:
        logger.warning("%s=%s must be >= 1; using %s", name, value, default)
        return default
    return value


# Threads for dask work outside the explicit zarr writes: the vCPUs of the ingest
# instance (OVH b3-16), so memory does not depend on the node a job lands on.
DASK_NUM_WORKERS = 4


def configure_zarr_limits(
    requested_workers: int, requested_async_concurrency: int
) -> tuple[int, int]:
    """Clamp zarr write parallelism so local stores do not exhaust open files."""
    workers = requested_workers
    async_concurrency = requested_async_concurrency
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY:
            # Reserve descriptor headroom for downloads/netcdf/wgrib IO.
            fd_budget = max(soft - 256, 1)
            worker_cap = max(1, fd_budget // 256)
            async_cap = max(1, fd_budget // 512)
            workers = min(workers, worker_cap)
            async_concurrency = min(async_concurrency, async_cap)
    except (ValueError, OSError) as exc:
        logger.warning("Unable to read nofile limit for zarr tuning: %s", exc)

    async_concurrency = min(async_concurrency, workers)
    if workers < requested_workers:
        logger.info(
            "Clamped zarr_store_workers from %s to %s based on nofile limits",
            requested_workers,
            workers,
        )
    if async_concurrency < requested_async_concurrency:
        logger.info(
            "Clamped zarr_async_concurrency from %s to %s based on nofile limits",
            requested_async_concurrency,
            async_concurrency,
        )

    # Local import keeps helper lightweight for non-zarr callers.
    import zarr

    zarr.config.set(
        {
            "async.concurrency": async_concurrency,
            # Encodes a whole shard in one thread. The default pipeline passes every
            # inner chunk through asyncio on its own, and a store has 10^5 of them.
            "codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline",
            # Its own default is the node's core count
            "codec_pipeline.max_workers": DASK_NUM_WORKERS,
        }
    )
    logger.info(
        "Configured zarr write parallelism: workers=%s, async_concurrency=%s",
        workers,
        async_concurrency,
    )
    return workers, async_concurrency


def configure_zarr_writes(
    default_workers: int = 2, default_async_concurrency: int = 2
) -> int:
    """Set up zarr write parallelism for an ingest run and return the worker count.

    Reads ``zarr_store_workers`` / ``zarr_async_concurrency`` from the environment,
    raises the open-file limit, and clamps both so large local stores do not run
    out of file descriptors.

    Dask work that names no worker count would otherwise take one thread per core
    of whatever node the job lands on, and peak memory scales with threads, so it
    gets a fixed count too (``dask_num_workers``).
    """
    import dask

    tune_nofile_limit()
    zarr_store_workers, _ = configure_zarr_limits(
        positive_int_env("zarr_store_workers", default_workers),
        positive_int_env("zarr_async_concurrency", default_async_concurrency),
    )
    dask.config.set(num_workers=positive_int_env("dask_num_workers", DASK_NUM_WORKERS))
    return zarr_store_workers


def make_herbie_save_dir(tmp_dir: str, prefix: str = "herbie") -> str:
    """Create a stable Herbie cache directory."""
    save_dir = os.path.join(tmp_dir, prefix)
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


# NOMADS pacing adapts: it starts at the configured interval, doubles (up to
# NOMADS_MAX_INTERVAL_S) whenever NOMADS answers like a rate-limited client
# (a redirect to its HTML block page, 429, 503, or a timeout), and eases back
# by NOMADS_INTERVAL_DECAY per normal answer, never below the configured value.
NOMADS_MAX_INTERVAL_S = 60.0
NOMADS_INTERVAL_DECAY = 0.95
NOMADS_THROTTLE_STATUS = {429, 503}


class _HerbieRequests:
    """Pace NOMADS probes, index reads, and GRIB requests together, backing off
    when NOMADS signals a rate limit."""

    RequestException = requests.RequestException

    def __init__(self, interval_s: float, timeout_s: int) -> None:
        self.min_interval_s = interval_s
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self._lock = Lock()
        self._last_request: float | None = None

    def _back_off(self, reason: str) -> None:
        previous = self.interval_s
        self.interval_s = min(NOMADS_MAX_INTERVAL_S, self.interval_s * 2)
        logger.warning(
            "NOMADS %s; request interval %.1f s -> %.1f s",
            reason,
            previous,
            self.interval_s,
        )

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        kwargs.setdefault("timeout", (10, self.timeout_s))
        request = getattr(requests, method)
        if (urlparse(str(url)).hostname or "").lower() != "nomads.ncep.noaa.gov":
            return request(url, **kwargs)

        # A NOMADS rate-limit redirect must not become a successful HTML download.
        kwargs["allow_redirects"] = False
        with self._lock:
            if self._last_request is not None:
                delay = self.interval_s - (time.monotonic() - self._last_request)
                if delay > 0:
                    time.sleep(delay)
            self._last_request = time.monotonic()
            try:
                response = request(url, **kwargs)
            except (requests.Timeout, requests.ConnectionError):
                self._back_off("timed out or dropped the connection")
                raise
            throttled = (
                300 <= response.status_code < 400
                or response.status_code in NOMADS_THROTTLE_STATUS
            )
            if throttled:
                self._back_off(f"returned HTTP {response.status_code}")
            else:
                self.interval_s = max(
                    self.min_interval_s, self.interval_s * NOMADS_INTERVAL_DECAY
                )
        if 300 <= response.status_code < 400:
            response.close()
            raise requests.HTTPError(
                f"NOMADS returned HTTP {response.status_code} for {url}",
                response=response,
            )
        return response

    def get(self, url: str, **kwargs) -> requests.Response:
        return self._request("get", url, **kwargs)

    def head(self, url: str, **kwargs) -> requests.Response:
        return self._request("head", url, **kwargs)


def configure_herbie_request_timeouts(
    request_timeout_s: int | None = None,
    *,
    nomads_request_interval_s: float | None = None,
) -> None:
    """Bound Herbie request times and pace every Herbie request to NOMADS.

    NOMADS rate-limits by client IP across all ingests, answering aggressive
    clients with redirects to an HTML page (#772), so pacing is always on. The
    starting (and minimum) interval comes from ``nomads_request_interval_seconds``
    (default 1 s) unless given, and it backs off when NOMADS pushes back (see
    ``_HerbieRequests``); calling again without an interval keeps the pacing
    already set up.
    Requests to other sources (AWS, Google, MSC, ECMWF) are not slowed down.
    """
    if request_timeout_s is None:
        request_timeout_s = positive_int_env("herbie_request_timeout_seconds", 120)

    from herbie import core

    Herbie = core.Herbie
    if nomads_request_interval_s is not None and nomads_request_interval_s <= 0:
        raise ValueError("NOMADS request interval must be positive")
    if isinstance(core.requests, _HerbieRequests):
        if nomads_request_interval_s is not None:
            core.requests.min_interval_s = nomads_request_interval_s
            core.requests.interval_s = nomads_request_interval_s
        core.requests.timeout_s = request_timeout_s
    else:
        if nomads_request_interval_s is None:
            nomads_request_interval_s = positive_int_env(
                "nomads_request_interval_seconds", 1
            )
        core.requests = _HerbieRequests(nomads_request_interval_s, request_timeout_s)

    if getattr(Herbie, "_pirate_weather_request_timeout_s", None) == request_timeout_s:
        return

    def _check_grib_with_timeout(self, url: str, min_content_length: int = 10) -> bool:
        try:
            head = core.requests.head(url, timeout=(10, request_timeout_s))
        except requests.RequestException:
            return False

        if not head.ok:
            return False
        content_length = head.headers.get("Content-Length")
        return content_length is not None and int(content_length) > min_content_length

    def _check_idx_with_timeout(
        self, url: str, verbose: bool = False
    ) -> tuple[bool, str | None]:
        for suffix in self.IDX_SUFFIX:
            if Path(url).suffix in {".grb", ".grib", ".grb2", ".grib2"}:
                idx_url = url.rsplit(".", maxsplit=1)[0] + suffix
            else:
                idx_url = url + suffix

            try:
                hostname = (urlparse(idx_url).hostname or "").lower()
                if hostname == "blob.core.windows.net" or hostname.endswith(
                    ".blob.core.windows.net"
                ):
                    dl_url = (
                        "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="
                        + idx_url
                    )
                    response = core.requests.get(
                        dl_url, timeout=(10, request_timeout_s)
                    )
                    idx_url = response.json()["href"]
                idx_exists = core.requests.head(
                    idx_url, timeout=(10, request_timeout_s)
                ).ok
            except requests.RequestException as exc:
                idx_exists = False
                if verbose:
                    print(f"Unable to get index file from {idx_url} due to error {exc}")

            if verbose:
                print(f"Herbie index URL: {idx_url}")
                print(f"Herbie index exists: {idx_exists}")
            if idx_exists:
                return idx_exists, idx_url

        return False, None

    Herbie._check_grib = _check_grib_with_timeout
    Herbie._check_idx = _check_idx_with_timeout
    Herbie._pirate_weather_request_timeout_s = request_timeout_s


def _is_remote_url(path_or_url: Any) -> bool:
    return str(path_or_url).startswith(("http://", "https://"))


def _download_full_herbie_file(
    herbie_ref,
    *,
    overwrite: bool,
    request_timeout_s: int,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download a full Herbie GRIB with request timeouts and atomic replacement."""
    out_file = Path(herbie_ref.get_localFilePath(None)).expanduser()
    grib_source = getattr(herbie_ref, "grib", None)
    if grib_source is None:
        raise RuntimeError(f"GRIB2 file not found: {herbie_ref!r}")
    return download_grib_file(
        grib_source,
        out_file,
        overwrite=overwrite,
        request_timeout_s=request_timeout_s,
        chunk_size=chunk_size,
    )


def download_grib_file(
    source: str | Path,
    out_file: str | Path,
    *,
    overwrite: bool,
    request_timeout_s: int,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download one whole GRIB file (or copy a local one) atomically.

    NOMADS URLs go through the paced Herbie client, so direct downloads share
    the same rate limit as Herbie's own requests.
    """
    out_file = Path(out_file).expanduser()
    if out_file.exists() and out_file.stat().st_size > 0 and not overwrite:
        return str(out_file)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_name(f"{out_file.name}.tmp.{os.getpid()}")
    if tmp_file.exists():
        tmp_file.unlink()

    try:
        if _is_remote_url(source):
            request_client = requests
            if (urlparse(str(source)).hostname or "").lower() == "nomads.ncep.noaa.gov":
                from herbie import core

                request_client = core.requests
            with request_client.get(
                str(source),
                stream=True,
                timeout=(10, request_timeout_s),
            ) as response:
                response.raise_for_status()
                with open(tmp_file, "wb") as file:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            file.write(chunk)
        else:
            source_path = Path(source).expanduser()
            if source_path.resolve() == out_file.resolve():
                if out_file.exists() and out_file.stat().st_size > 0:
                    return str(out_file)
                raise RuntimeError(f"Local GRIB file is empty or missing: {out_file}")
            shutil.copyfile(source_path, tmp_file)

        if not tmp_file.exists() or tmp_file.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty GRIB file: {out_file}")

        tmp_file.replace(out_file)
        return str(out_file)
    except Exception:
        if tmp_file.exists():
            tmp_file.unlink()
        raise


def _download_full_herbie_files(
    herbie_obj,
    *,
    overwrite: bool,
    max_threads: int,
    request_timeout_s: int,
    verbose: bool,
) -> list[str]:
    """Download full-file Herbie refs without relying on Herbie's no-timeout downloader."""
    refs = list(herbie_obj.file_exists)
    downloaded_paths: list[str] = []
    threads = min(len(refs), max_threads)
    if threads < 1:
        return downloaded_paths

    if verbose:
        logger.info(
            "Downloading %d full Herbie files with %d threads and %ss read timeout.",
            len(refs),
            threads,
            request_timeout_s,
        )
    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = [
            executor.submit(
                _download_full_herbie_file,
                ref,
                overwrite=overwrite,
                request_timeout_s=request_timeout_s,
            )
            for ref in refs
        ]
        for future in as_completed(futures):
            downloaded_paths.append(future.result())

    return downloaded_paths


def download_herbie_with_retry(
    herbie_obj,
    expected_count: int,
    dataset_name: str,
    retries: int,
    retry_sleep_s: int,
    search: Any = None,
    max_threads: int | None = None,
    overwrite_first_attempt: bool = False,
    verbose: bool = True,
) -> None:
    """Retry transient Herbie download failures and enforce expected file count."""
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        try:
            # Overwrite on retries to avoid keeping partial/corrupt files.
            download_kwargs = {
                "verbose": verbose,
                "overwrite": overwrite_first_attempt or attempt > 1,
            }
            if max_threads is not None:
                download_kwargs["max_threads"] = max_threads
            if search is None:
                downloaded = _download_full_herbie_files(
                    herbie_obj,
                    overwrite=download_kwargs["overwrite"],
                    max_threads=max_threads
                    if max_threads is not None
                    else positive_int_env("herbie_download_threads", 20),
                    request_timeout_s=positive_int_env(
                        "herbie_request_timeout_seconds", 120
                    ),
                    verbose=verbose,
                )
            else:
                downloaded = herbie_obj.download(search, **download_kwargs)

            downloaded_paths = []
            if downloaded is not None:
                if not isinstance(downloaded, list):
                    downloaded = [downloaded]
                downloaded_paths = [
                    str(Path(path).expanduser()) for path in downloaded if path
                ]

                if len(downloaded_paths) != expected_count:
                    raise RuntimeError(
                        f"Expected {expected_count} downloaded {dataset_name} paths "
                        f"but got {len(downloaded_paths)}"
                    )

            matched_refs = list(herbie_obj.file_exists)
            matched_count = len(matched_refs)
            if matched_count != expected_count:
                raise RuntimeError(
                    f"Expected {expected_count} {dataset_name} references "
                    f"but got {matched_count}"
                )

            # Herbie can report matched references even when local downloads fail;
            # verify every expected local GRIB path is present and non-empty.
            local_paths = downloaded_paths or build_herbie_grib_list(
                matched_refs, search
            )
            valid_local_paths = [
                p for p in local_paths if os.path.isfile(p) and os.path.getsize(p) > 0
            ]

            if len(valid_local_paths) == expected_count:
                if attempt > 1:
                    logger.info(
                        "%s download succeeded on retry %d/%d",
                        dataset_name,
                        attempt,
                        attempts,
                    )
                return

            missing_count = expected_count - len(valid_local_paths)
            raise RuntimeError(
                f"Expected {expected_count} downloaded {dataset_name} files but found "
                f"{len(valid_local_paths)} valid local files (missing {missing_count})"
            )
        except Exception as exc:
            if attempt == attempts:
                logger.exception(
                    "%s download failed after %d attempts",
                    dataset_name,
                    attempts,
                )
                raise

            sleep_s = retry_sleep_s * attempt
            logger.warning(
                "%s download attempt %d/%d failed (%s). Retrying in %ss",
                dataset_name,
                attempt,
                attempts,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)


def safe_herbie_local_file_path(
    herbie_obj, search: Any = None, retries: int = 3, retry_sleep_s: float = 0.1
) -> str:
    """Resolve a local Herbie path and repair file-vs-dir cache collisions."""
    from herbie import Path

    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            return str(Path(herbie_obj.get_localFilePath(search)).expand())
        except FileExistsError as exc:
            conflict_path = getattr(exc, "filename", None)
            if conflict_path and os.path.isfile(conflict_path):
                logger.info(
                    "Repairing Herbie cache path collision at: %s", conflict_path
                )
                os.remove(conflict_path)
                os.makedirs(conflict_path, exist_ok=True)
            elif conflict_path and not os.path.exists(conflict_path):
                os.makedirs(conflict_path, exist_ok=True)
            else:
                time.sleep(retry_sleep_s)

            if attempt == attempts - 1:
                raise

    raise RuntimeError("Unreachable Herbie local path resolution state")


def build_herbie_grib_list(
    file_refs, search: Any = None, retries: int = 3
) -> list[str]:
    """Build a list of local GRIB paths from Herbie file references."""
    return [
        safe_herbie_local_file_path(ref, search, retries=retries) for ref in file_refs
    ]


def close_store(store: object) -> None:
    """Close a zarr-like store if it exposes a close method."""
    close_fn = getattr(store, "close", None)
    if callable(close_fn):
        close_fn()


def clear_directory(path: str, keep: str | None = None) -> None:
    """Empty ``path`` (creating it if needed), optionally keeping one entry.

    The CMC ingests keep their Herbie download cache (``keep``) between runs so
    unchanged GRIB files are not downloaded again.
    """
    os.makedirs(path, exist_ok=True)
    keep_path = os.path.abspath(keep) if keep else None
    for entry in os.scandir(path):
        if os.path.abspath(entry.path) == keep_path:
            continue
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.remove(entry.path)


def prune_old_files(path: str, max_age_hours: float) -> None:
    """Delete files under ``path`` last modified more than ``max_age_hours`` ago.

    The CMC ingests keep their Herbie download cache between runs so unchanged
    GRIB files are not downloaded again; without pruning, one directory per
    run date accumulates forever. Directories left empty are removed too.
    """
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            file_path = os.path.join(root, name)
            if os.path.getmtime(file_path) < cutoff:
                os.remove(file_path)
                removed += 1
        for name in dirs:
            dir_path = os.path.join(root, name)
            if not os.listdir(dir_path):
                os.rmdir(dir_path)
    if removed:
        logger.info(
            "Pruned %d cached files older than %s h from %s",
            removed,
            max_age_hours,
            path,
        )


# Published stores are uploaded this many objects at a time. A 9,601-object store
# (8 KiB chunks) took 43 / 27 / 22 / 32 s to OVH at 64 / 128 / 256 / 512.
UPLOAD_CONCURRENCY = positive_int_env("upload_concurrency", 256)
# ...and at most about this many bytes at a time: 256 multi-MB shards at once
# (GFS) starved every request until obstore's 180 s retry budget ran out.
UPLOAD_INFLIGHT_BYTES = positive_int_env("upload_inflight_mib", 512) * 2**20
# Optional storage class for every S3 object, e.g. EXPRESS_ONEZONE for OVH High
# Performance (a default header is not signed, so it is set per upload).
S3_STORAGE_CLASS = os.getenv("s3_storage_class") or None


def open_remote(path: str, save_type: str, key: str = "", secret: str = ""):
    """Open the place an ingest publishes to as an obstore store.

    With ``save_type`` "S3", ``path`` is ``bucket/prefix``; ``s3_endpoint`` and
    ``s3_region`` point it at a non-AWS store such as OVH, and empty keys fall
    back to obstore's ``AWS_*`` environment variables. Anything else is a local
    directory (created if missing), so publishing and history use one code path
    whether the remote is a bucket or a disk.
    """
    import obstore.store

    if save_type == "S3":
        bucket, _, prefix = path.strip("/").partition("/")
        options = {
            "endpoint": os.getenv("s3_endpoint"),
            "region": os.getenv("s3_region"),
            "access_key_id": key,
            "secret_access_key": secret,
        }
        return obstore.store.S3Store(
            bucket,
            prefix=prefix or None,
            **{name: value for name, value in options.items() if value},
        )
    os.makedirs(path, exist_ok=True)
    return obstore.store.LocalStore(path)


def _put_attributes(remote) -> dict | None:
    import obstore.store

    if S3_STORAGE_CLASS and isinstance(remote, obstore.store.S3Store):
        return {"Storage-Class": S3_STORAGE_CLASS}
    return None


def _put_files(remote, uploads: list[tuple[str, str]]) -> None:
    """Upload ``(local_file, key)`` pairs, ``UPLOAD_CONCURRENCY`` at a time, or
    fewer for large files so about ``UPLOAD_INFLIGHT_BYTES`` are in flight.

    obstore retries each request itself (bounded by its default retry config).
    """
    import asyncio

    import obstore

    attributes = _put_attributes(remote)
    if not uploads:
        return
    mean_size = sum(os.path.getsize(local) for local, _ in uploads) / len(uploads)
    concurrency = max(
        1, min(UPLOAD_CONCURRENCY, int(UPLOAD_INFLIGHT_BYTES // max(mean_size, 1)))
    )

    async def put_all() -> None:
        semaphore = asyncio.Semaphore(concurrency)

        async def put(local_file: str, key: str) -> None:
            async with semaphore:
                await obstore.put_async(
                    remote, key, Path(local_file), attributes=attributes
                )

        await asyncio.gather(*(put(local, key) for local, key in uploads))

    asyncio.run(put_all())


def upload_store(local_path: str, remote, name: str) -> None:
    """Upload a local zarr directory store to ``name`` on the remote.

    Chunks go first, then the arrays' ``zarr.json``, then the store's root
    ``zarr.json``, so a store whose root metadata exists is complete (the history
    ingests check that). It overwrites in place and is not atomic, which is only
    safe for the history stores; final stores go through ``publish_store``.
    """
    chunk_files, array_metadata, root_metadata = [], [], []
    for dirpath, _, filenames in os.walk(local_path):
        for filename in filenames:
            local_file = os.path.join(dirpath, filename)
            relative = Path(local_file).relative_to(local_path).as_posix()
            if relative == "zarr.json":
                group = root_metadata
            elif filename == "zarr.json":
                group = array_metadata
            else:
                group = chunk_files
            group.append((local_file, f"{name}/{relative}"))
    for uploads in (chunk_files, array_metadata, root_metadata):
        _put_files(remote, uploads)


def current_pointer_name(store_name: str) -> str:
    """The pointer object naming the current version of a final store
    (``HRRR.zarr`` -> ``HRRR.current.json``)."""
    return store_name.removesuffix(".zarr") + ".current.json"


def publish_store(local_path: str, remote, name: str, run_time: Any = None) -> str:
    """Publish a final store as a new version, then point readers at it.

    The store is uploaded to ``<MODEL>/<UTC publish stamp>.zarr`` and only then
    is ``<MODEL>.current.json`` rewritten to name it, so the sync never copies a
    half-uploaded store or mixes shards (and their ``time`` attribute) from two
    runs. Versions older than the previous one are deleted afterwards; the
    previous one is kept so a sync that is copying it when the pointer moves
    can finish. Returns the published version path.
    """
    import json

    import obstore

    model = name.removesuffix(".zarr")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    version_path = f"{model}/{stamp}.zarr"
    upload_store(local_path, remote, version_path)

    pointer = {
        "store": version_path,
        "run_time": None if run_time is None else str(run_time),
    }
    obstore.put(
        remote,
        current_pointer_name(name),
        json.dumps(pointer).encode(),
        attributes=_put_attributes(remote),
    )

    delete_old_versions(remote, model)
    return version_path


CLEANUP_DELETE_BATCH = 200
CLEANUP_ATTEMPTS = 3
CLEANUP_RETRY_SECONDS = 5


def delete_old_versions(remote, model: str) -> None:
    """Delete the published versions of ``model`` older than the previous one.

    This is cleanup after the new version is live, so it never fails the run: a
    version that can't be deleted (object storage slow to answer bulk deletes)
    is logged and left for the next publish, which lists it again. Keys go in
    small batches, each tried a few times, and a version's root ``zarr.json`` is
    deleted last, in its own call once every other key is gone: versions are found
    by that file, and a bulk delete can remove some keys of a batch and still fail,
    so deleting it with the chunks could orphan the rest of the version for good.
    """
    import obstore

    try:
        versions = sorted(
            prefix.rstrip("/")
            for prefix in obstore.list_with_delimiter(remote, prefix=f"{model}/")[
                "common_prefixes"
            ]
            # A local remote keeps the empty directories of deleted versions
            if prefix.rstrip("/").endswith(".zarr")
            and remote_object_exists(remote, f"{prefix.rstrip('/')}/zarr.json")
        )
    except Exception:
        logger.warning(
            "Could not list old versions of %s; the next publish will clean up",
            model,
            exc_info=True,
        )
        return
    for old_version in versions[:-2]:
        root = f"{old_version}/zarr.json"
        try:
            old_keys = [
                meta["path"]
                for batch in obstore.list(remote, prefix=f"{old_version}/")
                for meta in batch
                if meta["path"] != root
            ]
            batches = [
                old_keys[start : start + CLEANUP_DELETE_BATCH]
                for start in range(0, len(old_keys), CLEANUP_DELETE_BATCH)
            ]
            for keys in [*batches, [root]]:
                for attempt in range(1, CLEANUP_ATTEMPTS + 1):
                    try:
                        obstore.delete(remote, keys)
                        break
                    except Exception:
                        if attempt == CLEANUP_ATTEMPTS:
                            raise
                        time.sleep(CLEANUP_RETRY_SECONDS * attempt)
        except Exception:
            logger.warning(
                "Could not delete old published version %s; the next publish "
                "will retry",
                old_version,
                exc_info=True,
            )
            continue
        logger.info("Deleted old published version %s", old_version)


def read_published_run_time(remote, time_pickle_name: str) -> Any | None:
    """Return the run time recorded by the last published ingest, or None.

    Every ingest publishes ``<MODEL>.time.pickle`` next to its store; comparing it
    with the newest available run is how a scheduled ingest decides whether there
    is anything new to process.
    """
    import obstore

    try:
        return pickle.loads(obstore.get(remote, time_pickle_name).bytes())
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return None


def publish_ingest_run(
    output_names: Iterable[str],
    run_time: Any,
    time_pickle_name: str,
    *,
    process_dir: str,
    remote,
) -> None:
    """Publish a finished run: its outputs first, then ``<MODEL>.time.pickle``.

    ``output_names`` are entries in ``process_dir``: final zarr stores such as
    ``GEFS.zarr`` (published as a new version, see ``publish_store``) or side
    files the API reads. The run-time pickle is how the next scheduled ingest
    sees that a new run exists, so it is only written once every output is in
    place.
    """
    import obstore

    for name in output_names:
        source_path = os.path.join(process_dir, name)
        if os.path.isdir(source_path):
            publish_store(source_path, remote, name, run_time)
        else:
            _put_files(remote, [(source_path, name)])
        logger.info("Published %s", name)

    obstore.put(
        remote,
        time_pickle_name,
        pickle.dumps(run_time),
        attributes=_put_attributes(remote),
    )


def bitround_variables(stacked: da.Array, variables: Sequence[str]) -> da.Array:
    """Bitround each variable of a ``(variable, ...)`` float32 array to its
    ``KEEPBITS`` precision (round to nearest, ties to even, as numcodecs BitRound).

    The dropped mantissa bits become zeros, which compress far better; NaN stays
    NaN. A store chunk holds every variable, so this cannot be a zarr codec (one
    setting per chunk) and is applied before writing. An unknown variable raises
    rather than being stored at a guessed precision.
    """
    if len(variables) != stacked.shape[0]:
        raise ValueError(
            f"{len(variables)} variable names for {stacked.shape[0]} stacked variables"
        )
    keepbits = np.array([KEEPBITS[name] for name in variables])

    def round_block(block, block_info=None):
        start, stop = block_info[0]["array-location"][0]
        bits = np.ascontiguousarray(block, dtype=np.float32).view(np.uint32).copy()
        for offset, keep in enumerate(keepbits[start:stop]):
            if keep >= EXACT_BITS:
                continue
            dropped = EXACT_BITS - int(keep)
            half = np.uint32((1 << (dropped - 1)) - 1)
            variable_bits = bits[offset]
            variable_bits += (
                (variable_bits >> np.uint32(dropped)) & np.uint32(1)
            ) + half
            variable_bits &= np.uint32((0xFFFFFFFF >> dropped) << dropped)
        return bits.view(np.float32)

    return stacked.astype("float32").map_blocks(round_block, dtype="float32")


def write_final_zarr(
    stacked: da.Array,
    store_path: str,
    final_chunk: int,
    shard: int,
    zarr_store_workers: int,
    variables: Sequence[str],
    times: Sequence[float],
    *,
    time_chunk: int | None = None,
    time_shard: int | None = None,
    extra_attributes: dict | None = None,
) -> None:
    """Write the final ``(variable, time, y, x)`` array the API reads.

    One chunk holds every variable and time step for a ``final_chunk`` square of
    grid cells, so a point forecast is a single chunk read, and chunks are
    grouped into ``shard`` square shard files (``FINAL_SHARD_SIZES``).
    ``stacked`` must already be padded to a multiple of ``final_chunk``;
    ``variables`` names its first axis and sets each variable's precision
    (``bitround_variables``). ``store_path`` is a local directory store,
    published with ``publish_ingest_run``.

    The valid times are not stored in the array. ``times`` (Unix seconds, one per
    time step) goes in the array's ``time`` attribute and the API reader puts it
    back as column 0 of every point read, so a chunk holds only forecast values.

    Sharded and read with tensorstore, a 16-model API request took ~1.3 ms
    against ~10 ms for the unsharded store through zarr-python, and a store is a
    few hundred files instead of 10^5 (Notes/STORAGE_AND_READ_BENCHMARKS.md).
    Chunks that are entirely NaN are left out of their shard; readers return the
    NaN fill value for them. Each run publishes to a new versioned path, so no
    chunk of a previous run has to be overwritten.

    ``time_chunk`` and ``time_shard`` (``FINAL_TIME_CHUNKS``) chunk the time
    axis too, for CFS only: its 4,411 hourly steps make an all-times chunk ~150x
    what a future-day request (~24-30 rows, read with ``zarr_read_window``)
    needs. Left as None, a chunk and shard hold every time step, as for every
    other store. ``extra_attributes`` are stored next to ``time`` and
    ``variables`` (CFS's ``ensemble_end``).

    Dask writes one shard per task (whatever ``stacked``'s chunks), which is why ``FINAL_SHARD_SIZES`` keeps a
    shard under ~150 MB uncompressed. Blosc zstd with byte shuffle beat bit
    shuffle, no shuffle, lz4, zstd 1 and 9 (9 was 7% smaller but wrote 9x
    slower), a time-innermost chunk order and pcodec on size or read time.
    """
    import dask
    import zarr

    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) != stacked.shape[1]:
        raise ValueError(
            f"{times.shape} times for an array with {stacked.shape[1]} time steps"
        )
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be finite and strictly increasing")
    if shard % final_chunk:
        raise ValueError(f"shard {shard} is not a multiple of chunk {final_chunk}")
    if (time_chunk is None) != (time_shard is None):
        raise ValueError("time_chunk and time_shard must be given together")
    if time_chunk is None:
        time_chunk = time_shard = stacked.shape[1]
    elif time_chunk < 1 or time_shard % time_chunk:
        raise ValueError(
            f"time shard {time_shard} is not a multiple of time chunk {time_chunk}"
        )

    store = zarr.storage.LocalStore(store_path)
    zarr_array = zarr.create_array(
        store=store,
        shape=stacked.shape,
        shards=(stacked.shape[0], time_shard, shard, shard),
        chunks=(stacked.shape[0], time_chunk, final_chunk, final_chunk),
        compressors=zarr.codecs.BloscCodec(cname="zstd", clevel=3),
        dtype="float32",
        attributes={
            "time": [round(t) for t in times],
            "variables": list(variables),
            **(extra_attributes or {}),
        },
    )

    # dask rechunks to "auto" blocks made of whole shards before writing to a
    # sharded array; capping a block at one shard's bytes makes it exactly one
    # shard, so a task never holds more than one (see FINAL_SHARD_SIZES).
    shard_bytes = stacked.shape[0] * time_shard * shard * shard * 4
    with dask.config.set(
        {"array.chunk-size": shard_bytes},
        scheduler="threads",
        num_workers=zarr_store_workers,
    ):
        bitround_variables(stacked, variables).to_zarr(
            zarr_array, overwrite=True, compute=True
        )
    close_store(store)


def encode_era5_archive_field(name: str, values: np.ndarray) -> np.ndarray:
    """Encode one week of an ERA5 archive variable, ``(time, y, x)`` in API units,
    as int16 per ``ERA5_ARCHIVE_ENCODING``; ``ERA5_ARCHIVE_DELTA_VARS`` become
    hour-to-hour differences along time (first hour absolute).

    Quantized integers compress far better than bitrounded floats (1885 -> 953
    MiB per week with bitshuffle, measured 2026-11-03), and a linear step keeps
    an absolute precision where bitrounding kept a relative one (0.125 K at
    300 K). NaN is allowed only in ``ERA5_ARCHIVE_NAN_VARS`` and is stored as
    ``ERA5_ARCHIVE_FILL``. A value outside int16 raises rather than being
    clipped into the store.
    """
    from API.constants.model_const import (
        ERA5_ARCHIVE_DELTA_VARS,
        ERA5_ARCHIVE_ENCODING,
        ERA5_ARCHIVE_FILL,
        ERA5_ARCHIVE_NAN_VARS,
    )

    kind, step_or_scale, offset = ERA5_ARCHIVE_ENCODING[name]
    missing = np.isnan(values)
    if missing.any() and name not in ERA5_ARCHIVE_NAN_VARS:
        raise ValueError(f"ERA5 {name} has NaN values; not encoding the week")
    if np.isinf(values).any():
        raise ValueError(f"ERA5 {name} has infinite values; not encoding the week")
    if kind == "lin":
        scaled = (values - offset) / step_or_scale
    else:
        # ERA5 packing leaves accumulations of about -1e-9: zero precipitation.
        scaled = np.sqrt(np.clip(values, 0, None)) * step_or_scale
    scaled = np.rint(np.where(missing, 0, scaled))
    is_delta = name in ERA5_ARCHIVE_DELTA_VARS
    # Delta variables stay within half the range so every difference fits int16.
    limit = 16383 if is_delta else 32767
    if np.abs(scaled).max() > limit:
        raise OverflowError(f"ERA5 {name} exceeds its int16 encoding range")
    encoded = scaled.astype(np.int16)
    del scaled
    encoded[missing] = ERA5_ARCHIVE_FILL
    if is_delta:
        encoded[1:] = np.diff(encoded, axis=0)
    return encoded


def write_era5_archive_zarr(
    stacked: np.ndarray,
    store_path: str,
    chunk: int,
    shard: int,
    zarr_store_workers: int,
    attributes: dict,
) -> None:
    """Write one week of the ERA5 archive: an int16 ``(variable, time, y, x)``
    array from ``encode_era5_archive_field``, inner chunks of every variable and
    hour for a ``chunk`` square, in ``shard`` square shards, Blosc zstd 3 with
    bitshuffle.

    Bitshuffle beat byte shuffle by 15-20 % on these small integers (byte
    shuffle won for bitrounded floats); zstd 9 was only 3.5 % smaller and ~30x
    slower. One band of shards is written per call, which keeps zarr's encode
    buffers to one band rather than the week.
    """
    import zarr

    from API.constants.model_const import ERA5_ARCHIVE_FILL

    if stacked.dtype != np.int16 or stacked.ndim != 4:
        raise ValueError(
            f"Expected int16 (variable, time, y, x), got {stacked.dtype} {stacked.shape}"
        )
    if shard % chunk or stacked.shape[2] % chunk or stacked.shape[3] % chunk:
        raise ValueError(f"{stacked.shape} is not a whole number of {chunk} chunks")
    times = np.asarray(attributes["time"], dtype=float)
    if len(times) != stacked.shape[1] or np.any(np.diff(times) <= 0):
        raise ValueError(
            "time attribute must match the array's strictly increasing hours"
        )

    array = zarr.create_array(
        store=zarr.storage.LocalStore(store_path),
        shape=stacked.shape,
        chunks=(stacked.shape[0], stacked.shape[1], chunk, chunk),
        shards=(stacked.shape[0], stacked.shape[1], shard, shard),
        dtype="int16",
        fill_value=ERA5_ARCHIVE_FILL,
        compressors=zarr.codecs.BloscCodec(
            cname="zstd", clevel=3, shuffle="bitshuffle", typesize=2
        ),
        dimension_names=("variable", "time", "latitude", "longitude"),
        attributes={**attributes, "fill_value": ERA5_ARCHIVE_FILL},
        overwrite=True,
    )
    with zarr.config.set({"threading.max_workers": zarr_store_workers}):
        for y0 in range(0, stacked.shape[2], shard):
            array[:, :, y0 : y0 + shard, :] = stacked[:, :, y0 : y0 + shard, :]


def remote_object_exists(remote, key: str) -> bool:
    """True if ``key`` exists on the remote (a local remote raises a different error)."""
    import obstore

    try:
        obstore.head(remote, key)
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return False
    return True


def history_store_exists(remote, name: str) -> bool:
    """True once history store ``name`` is fully published (root metadata last)."""
    return remote_object_exists(remote, f"{name}/zarr.json")


def publish_history_store(local_path: str, remote, name: str) -> None:
    """Upload one finished history store to the history remote, then drop it."""
    upload_store(local_path, remote, name)
    shutil.rmtree(local_path, ignore_errors=True)
    logger.info("Published history store %s", name)


def shard_whole_variables(ds: "xr.Dataset", encoding: dict | None = None):
    """Give every data variable of a history store a single shard, so a store is
    one object per variable instead of one per chunk (GFS: 30 instead of 3,600).

    Inner chunks stay as given (``encoding[var]["chunks"]``, else the dask
    chunks). Returns the dataset rechunked to one dask chunk per variable, since
    zarr cannot write parts of one shard from several tasks, and the encoding
    to pass to ``to_zarr``.
    """
    encoding = {name: dict(value) for name, value in (encoding or {}).items()}
    for name, variable in ds.data_vars.items():
        inner = encoding.get(name, {}).get("chunks") or tuple(
            sizes[0] for sizes in (variable.chunks or [(n,) for n in variable.shape])
        )
        shards = tuple(
            -(-size // chunk) * chunk for size, chunk in zip(variable.shape, inner)
        )
        encoding.setdefault(name, {}).update(chunks=tuple(inner), shards=shards)
    return ds.chunk(dict.fromkeys(ds.dims, -1)), encoding


# History stores are downloaded with this many requests in flight. OVH answers a
# GET in 100-400 ms, so the merge's dask threads reading one chunk each (~12 in
# flight) got 3-4 MB/s: GFS spent ~45 min reading 8.8 GB of history.
HISTORY_DOWNLOAD_CONCURRENCY = positive_int_env("history_download_concurrency", 64)
# History stores are opened, and their times read, this many at a time.
HISTORY_OPEN_CONCURRENCY = positive_int_env("history_open_concurrency", 32)


def map_history_stores(func, items: Iterable) -> list:
    """``[func(item) for item in items]``, ``HISTORY_OPEN_CONCURRENCY`` at a time;
    for the round trips to many history stores. The first error is raised."""
    with ThreadPoolExecutor(max_workers=HISTORY_OPEN_CONCURRENCY) as pool:
        return list(pool.map(func, items))


def download_history_stores(remote, names: Iterable[str], local_dir: str) -> list[str]:
    """Copy published history stores to ``local_dir``; returns their local paths.

    Every history run is published before the merge, so a missing store means it
    was lost and the run fails rather than publishing a forecast with a gap.
    Objects stream to disk ``HISTORY_DOWNLOAD_CONCURRENCY`` at a time; the merge
    then reads local files instead of one S3 round trip per chunk.
    """
    import asyncio

    import obstore

    names = list(names)
    missing = [
        name
        for name, exists in zip(
            names,
            map_history_stores(lambda name: history_store_exists(remote, name), names),
            strict=True,
        )
        if not exists
    ]
    if missing:
        raise RuntimeError(f"History stores {missing} are missing from {remote}")

    keys = [
        meta["path"]
        for listing in map_history_stores(
            lambda name: [
                m for batch in obstore.list(remote, prefix=f"{name}/") for m in batch
            ],
            names,
        )
        for meta in listing
    ]

    async def get_all() -> None:
        semaphore = asyncio.Semaphore(HISTORY_DOWNLOAD_CONCURRENCY)

        async def get(key: str) -> None:
            local_file = os.path.join(local_dir, key)
            os.makedirs(os.path.dirname(local_file), exist_ok=True)
            async with semaphore:
                result = await obstore.get_async(remote, key)
                # Streamed straight to local disk, which is fast next to S3, so
                # memory stays bounded however large the shards are
                with open(local_file, "wb") as fh:  # noqa: ASYNC230
                    async for chunk in result.stream():
                        fh.write(chunk)

        await asyncio.gather(*(get(key) for key in keys))

    started = time.time()
    asyncio.run(get_all())
    logger.info(
        "Downloaded %d history stores (%d objects) in %.1f s",
        len(names),
        len(keys),
        time.time() - started,
    )
    return [os.path.join(local_dir, name) for name in names]


def open_history_store(
    remote, name: str, expected_vars: Iterable[str], local_path: str | None = None
):
    """Open a published history store read-only: the copy at ``local_path``
    (see ``download_history_stores``), else straight from the remote.

    A store missing an expected variable (written by an older ingest) is deleted
    from the remote so the next run rebuilds it, and the run fails.
    """
    import obstore
    import zarr

    if local_path is not None:
        group = zarr.open_group(
            zarr.storage.LocalStore(local_path, read_only=True), mode="r"
        )
    else:
        if not history_store_exists(remote, name):
            raise RuntimeError(f"History store {name} is missing from {remote}")
        group = zarr.open_group(
            zarr.storage.ObjectStore(remote, read_only=True), path=name, mode="r"
        )
    missing_vars = sorted(set(expected_vars) - set(group.keys()))
    if missing_vars:
        stale_keys = [
            meta["path"]
            for batch in obstore.list(remote, prefix=f"{name}/")
            for meta in batch
        ]
        obstore.delete(remote, stale_keys)
        raise ValueError(
            f"History store {name} is missing variables {missing_vars}; "
            "deleted it so the next run rebuilds it"
        )
    return group


def open_history_arrays(
    remote, names: Iterable[str], expected_vars: Iterable[str], local_dir: str
):
    """Download published history stores and open them, each as ``{name: array}``.

    Same checks as ``download_history_stores`` and ``open_history_store``.
    """
    names = list(names)
    expected_vars = tuple(expected_vars)
    local_paths = download_history_stores(remote, names, local_dir)
    return map_history_stores(
        lambda pair: dict(
            open_history_store(remote, pair[0], expected_vars, pair[1]).arrays()
        ),
        list(zip(names, local_paths, strict=True)),
    )


def mask_invalid_data(daskArray, ignoreAxis=None):
    """Masks invalid data in a (variable, time, y, x) dask array."""
    # TODO: Update to mask for each variable according to reasonable values, as opposed to this global mask
    valid_mask = (daskArray >= VALID_DATA_MIN) & (daskArray <= VALID_DATA_MAX)

    # Leave the variables in ignoreAxis unmasked
    if ignoreAxis is not None:
        for i in ignoreAxis:
            valid_mask[i, :, :, :] = True
    return da.where(valid_mask, daskArray, MISSING_DATA)


def mask_invalid_refc(xrArr: "xr.DataArray") -> "xr.DataArray":
    """Masks REFC values less than 5, setting them to 0.

    Args:
        xrArr: The input xarray DataArray with REFC values.

    Returns:
        The masked xarray DataArray.
    """
    return xrArr.where(xrArr >= REFC_THRESHOLD, 0)


def stack_process_tiles(
    variable_arrays: Sequence[Sequence],
    process_chunk: int,
    unmasked_variables: Iterable[int] = (),
) -> da.Array:
    """Stack per-variable ``(time, y, x)`` arrays into the ``(variable, time, y, x)``
    layout, as float32 with out-of-range values set to NaN (``mask_invalid_data``).

    ``variable_arrays[i]`` lists the arrays that hold variable ``i``, in time
    order: one process zarr array, or the history stores followed by the
    forecast. They are zarr arrays chunked in ``process_chunk`` tiles, or anything
    else sliced the same way. ``unmasked_variables`` are indices kept as they are.

    One task reads one tile of one variable straight from those arrays, so the
    result can go into the interpolation and the final write. The ingests used
    to build the stack as a dask graph and write it to a ``_stack.zarr`` first,
    a copy of the whole run that took NBM a minute. A block holds one variable,
    as the blocks read back from that copy did: with every variable in a block,
    NBM's interpolation peaked at 8 GiB instead of 2.5.
    """
    time_steps = [sum(part.shape[0] for part in parts) for parts in variable_arrays]
    grid_shape = variable_arrays[0][0].shape[1:]
    if len(set(time_steps)) != 1:
        raise ValueError(f"Variables have different time step counts: {time_steps}")
    # Tiles are cut from the first array's grid, so any other grid would be cropped
    # without an error
    for var_index, parts in enumerate(variable_arrays):
        wrong_shapes = [part.shape for part in parts if part.shape[1:] != grid_shape]
        if wrong_shapes:
            raise ValueError(
                f"Variable {var_index} holds shapes {wrong_shapes}, expected the grid "
                f"{grid_shape}"
            )
    unmasked = set(unmasked_variables)

    def read_tile(block_info=None):
        (var_index, _), _, rows, columns = block_info[None]["array-location"]
        y, x = slice(*rows), slice(*columns)
        tile = np.empty(block_info[None]["chunk-shape"], dtype="float32")
        step = 0
        for part in variable_arrays[var_index]:
            tile[0, step : step + part.shape[0]] = part[:, y, x]
            step += part.shape[0]
        if var_index not in unmasked:
            valid = (tile >= VALID_DATA_MIN) & (tile <= VALID_DATA_MAX)
            tile[~valid] = MISSING_DATA
        return tile

    return da.map_blocks(
        read_tile,
        chunks=da.core.normalize_chunks(
            (1, time_steps[0], process_chunk, process_chunk),
            shape=(len(variable_arrays), time_steps[0], *grid_shape),
        ),
        dtype="float32",
    )


# Function to get the list of GRIB files from the forecast subscription, used by NBM
def validate_grib_stats(gribCheck, excluded_variables: Iterable[str] | None = None):
    """
    Inspect gribCheck.stdout (from `wgrib2 … -stats`) for min/max values,
    print any out-of-range records, and exit(10) if invalid data is found.

    Expects:
      - gribCheck.stdout: the full stdout string
      - globals: VALID_DATA_MIN, VALID_DATA_MAX
    """
    excluded_variables = set(excluded_variables or [])

    # extract all mins and maxs
    number_pattern = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    minValues = [
        float(m) for m in re.findall(rf"min=({number_pattern})", gribCheck.stdout)
    ]
    maxValues = [
        float(M) for M in re.findall(rf"max=({number_pattern})", gribCheck.stdout)
    ]

    # extract variable names (4th field)
    varNames = re.findall(r"(?m)^(?:[^:]+:){3}([^:]+):", gribCheck.stdout)
    # ensure we found at least one variable
    if not varNames:
        logger.error("Error: no variables found in GRIB stats output.")
        return False

    # extract forecast lead times (6th field)
    varTimes = re.findall(r"(?m)^(?:[^:]+:){5}([^:]+):", gribCheck.stdout)

    # find any indices where data is out of range
    # TODO: This would be better if we checked against a dictionary of valid ranges defined per variable
    invalidIdxs = [
        i
        for i, (var, mn, mx) in enumerate(zip(varNames, minValues, maxValues))
        if var not in excluded_variables
        and (mn < VALID_DATA_MIN or mx > VALID_DATA_MAX)
    ]

    if invalidIdxs:
        logger.error("Invalid data found in grib files:")
        for i in invalidIdxs:
            logger.error("  Variable : %s", varNames[i])
            logger.error("  Time     : %s", varTimes[i])
            logger.error("  Min/Max  : %s / %s", minValues[i], maxValues[i])
            logger.error("---")
        logger.error("Exiting due to invalid data in grib files.")

        # Return False to indicate validation failure, allowing caller to handle exit or retry logic
        return False

    else:
        logger.info("All grib files passed validation checks.")
        # compute overall min/max for each variable across all times
        varExtremes = {}
        for var, mn, mx in zip(varNames, minValues, maxValues):
            lo, hi = varExtremes.setdefault(var, [mn, mx])
            varExtremes[var][0] = min(lo, mn)
            varExtremes[var][1] = max(hi, mx)

        # print overall extremes
        logger.info("Overall min/max for each variable across all times:")
        for var, (mn, mx) in varExtremes.items():
            logger.info("  %s: min=%s, max=%s", var, mn, mx)

    # all good
    return True


def pad_to_chunk_size(dask_array: da.Array, final_chunk: int) -> da.Array:
    """Pad a 4D dask array so its Y and X dimensions are multiples of final_chunk.

    This ensures efficient zarr storage by aligning spatial dimensions to chunk boundaries.
    Padding is done with NaN values on the right and bottom edges.

    Args:
        dask_array: 4D dask array with shape (var, time, y, x).
        final_chunk: The target chunk size for spatial dimensions.

    Returns:
        Padded dask array with y and x dimensions that are multiples of final_chunk.
        If no padding is needed, returns the original array.
    """
    y, x = dask_array.shape[2], dask_array.shape[3]
    pad_y = (-y) % final_chunk  # 0..(final_chunk - 1)
    pad_x = (-x) % final_chunk  # 0..(final_chunk - 1)

    # Only pad if necessary
    if pad_y or pad_x:
        return da.pad(
            dask_array,
            ((0, 0), (0, 0), (0, pad_y), (0, pad_x)),
            mode="constant",
            constant_values=np.nan,
        )
    return dask_array


def earth_relative_wind_components(
    ugrd: xr.DataArray, vgrd: xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative winds on a Lambert conformal grid to earth-relative.

    Grid north leans away from true north by the meridian convergence, which on
    a tangent Lambert cone is ``sin(latin) * (lon - LoV)``. Each point's rotation
    comes from its own GRIB latitude/longitude because Herbie's cfgrib datasets
    have index-only x/y dimensions (0, 1, 2...), not projection metres. A
    projected vector transform is avoided as well: going through PlateCarree
    measures angles in degree space, which skews diagonal winds with latitude.

    Args:
        ugrd: Grid-relative u-component, with ``metpy_crs``, ``latitude`` and
            ``longitude`` coordinates.
        vgrd: Grid-relative v-component on the same grid.

    Returns:
        The earth-relative u- and v-components.

    Raises:
        ValueError: If the projection is a secant cone (two different standard
            parallels), which this formula does not cover.
    """
    crs_params = ugrd.metpy_crs.metpy.cartopy_crs.proj4_params
    if crs_params["lat_1"] != crs_params["lat_2"]:
        raise ValueError(
            "Expected a tangent Lambert cone, got standard parallels "
            f"{crs_params['lat_1']} and {crs_params['lat_2']}"
        )

    cone_factor = np.sin(np.radians(crs_params["lat_1"]))
    degrees_from_lov = (ugrd.longitude.values - crs_params["lon_0"] + 180.0) % 360.0
    degrees_from_lov -= 180.0
    convergence = cone_factor * np.radians(degrees_from_lov)
    cos_convergence = np.cos(convergence)
    sin_convergence = np.sin(convergence)

    u_earth = ugrd.values * cos_convergence + vgrd.values * sin_convergence
    v_earth = vgrd.values * cos_convergence - ugrd.values * sin_convergence
    return u_earth, v_earth


def rotated_latlon_grid_geometry(
    north_pole_lat: float,
    north_pole_lon: float,
    rlat: np.ndarray,
    rlon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geographic position and wind rotation angle of a rotated lat-lon grid.

    wgrib2 cannot rotate winds on a rotated lat-lon grid in place: -new_grid has
    no rotated lat-lon target, and its NetCDF output leaves U/V grid-relative.
    The rotation is fixed by the grid geometry, so it is computed here once per
    run. The angle is the bearing of the grid's +x (rotated east) axis measured
    counterclockwise from true east, found by stepping a small distance along
    the rotated longitude at every point; earth-relative winds are then

        u_earth = u * cos(angle) - v * sin(angle)
        v_earth = u * sin(angle) + v * cos(angle)

    Args:
        north_pole_lat: Latitude of the rotated grid's north pole (degrees). GRIB
            gives the south pole, whose negated latitude this is.
        north_pole_lon: Longitude of the rotated north pole (degrees), the GRIB
            south-pole longitude minus 180.
        rlat: Rotated latitudes of the grid rows (degrees, south to north).
        rlon: Rotated longitudes of the grid columns (degrees, -180 to 180).

    Returns:
        ``(lat, lon, angle)``: geographic latitude and longitude (degrees,
        longitude in -180..180) and the rotation angle (radians), each (y, x).
    """
    rotated_crs = ccrs.RotatedPole(
        pole_longitude=north_pole_lon, pole_latitude=north_pole_lat
    )
    geographic_crs = ccrs.PlateCarree()
    rlon_grid, rlat_grid = np.meshgrid(rlon, rlat)

    centre = geographic_crs.transform_points(rotated_crs, rlon_grid, rlat_grid)
    # A central difference of 1e-3 rotated degrees (~100 m) along rotated east
    step_deg = 1e-3
    west = geographic_crs.transform_points(rotated_crs, rlon_grid - step_deg, rlat_grid)
    east = geographic_crs.transform_points(rotated_crs, rlon_grid + step_deg, rlat_grid)
    dlon_deg = ((east[..., 0] - west[..., 0] + 180.0) % 360.0) - 180.0
    mid_lat_rad = np.radians((east[..., 1] + west[..., 1]) / 2.0)
    d_east = np.radians(dlon_deg) * np.cos(mid_lat_rad)
    d_north = np.radians(east[..., 1] - west[..., 1])
    angle = np.arctan2(d_north, d_east)

    return centre[..., 1], centre[..., 0], angle


def pack_member_mask(wet_members, member_count: int, label: str = "") -> list:
    """Pack a ``(member, ...)`` boolean array into float32 bitmask words.

    Bit m of word w is set when member ``MEMBER_MASK_BITS_PER_WORD * w + m`` is
    wet. The words hold integers below 2^24, which float32 represents exactly, so
    they survive the float32 store (``KEEPBITS`` keeps them exact). Works on numpy
    and dask arrays; the member count is checked so a run with a different
    ensemble size fails before anything is published, naming ``label`` (model and
    run) in the error.
    """
    if wet_members.shape[0] != member_count:
        raise RuntimeError(
            f"{label or 'Ensemble'} has {wet_members.shape[0]} members, expected "
            f"{member_count} (shared_const.ENSEMBLE_MEMBER_COUNTS)"
        )
    words = []
    for first in range(0, member_count, MEMBER_MASK_BITS_PER_WORD):
        last = min(first + MEMBER_MASK_BITS_PER_WORD, member_count)
        # One member at a time: a whole-word temporary would be 24 members' worth
        # of uint32 (0.6 GB per ECMWF lead at 0.1 degrees)
        word = None
        for bit, member in enumerate(range(first, last)):
            member_bit = wet_members[member].astype(np.uint32) << np.uint32(bit)
            word = member_bit if word is None else word | member_bit
        words.append(word.astype(np.float32))
    return words


def member_type_vote(wet, *type_totals) -> np.ndarray:
    """One ensemble member's precipitation-type vote at each lead and cell (GEPS
    and REPS, which have no categorical type).

    ``type_totals`` are the member's run-total accumulations of each type,
    ``(time, ...)`` numpy arrays with every lead, and ``wet`` its mask of leads
    above ``ENSEMBLE_PRECIP_PROB_THRESHOLD_MM_H``. Returns int8 codes: 0 where the
    member doesn't vote (dry, or no type accumulating), else 1 + the index of the
    type that accumulated most over the lead's interval. All types share a lead's
    interval, so that is the type with the largest rate; a tie goes to the first.
    One float32 pass over a member's tile, used through ``dask.array.map_blocks``.
    """
    code = np.zeros(wet.shape, dtype=np.int8)
    largest = None
    for type_index, totals in enumerate(type_totals):
        increment = totals.astype(np.float32, copy=True)
        increment[1:] -= totals[:-1]
        if largest is None:
            largest = increment
            code[:] = 1
        else:
            code[increment > largest] = type_index + 1
            np.maximum(largest, increment, out=largest)
    code[~(wet & (largest > 0))] = 0
    return code


def type_vote_shares(codes, type_count: int, member_count: int) -> list:
    """Each type's share of all members from ``(member, ...)`` ``member_type_vote``
    codes: dry members don't vote, so the shares sum to at most the precipitation
    probability."""
    return [
        (codes == type_index + 1).sum(axis=0) / member_count
        for type_index in range(type_count)
    ]


def interp_time_take_blend(
    arr: da.Array,
    stacked_timesUnix: np.ndarray,
    hourly_timesUnix: np.ndarray,
    nearest_vars: int | Iterable[int] | None = None,  # var indices using NN
    dtype: str = "float32",
    fill_value: float = np.nan,
    time_axis: int = 1,
    direction_vars: int | Iterable[int] | None = None,  # var indices in degrees
    next_lead_vars: int | Iterable[int] | None = None,  # var indices per interval
) -> da.Array:
    r"""Interpolate model data along the time dimension via gather-and-blend.

    The helper assumes the input has shape \(V, T, Y, X\) and that time is
    the second axis. It gathers the values for the two surrounding stored
    times within each block, then linearly blends them using the fractional
    offset between ``stacked_timesUnix`` and ``hourly_timesUnix``. Points that
    fall outside the time range defined by ``stacked_timesUnix`` are filled with
    ``fill_value``. Optionally, a subset of variable indices may be overridden
    with nearest-neighbor interpolation instead of the blended values.

    Args:
        arr: Chunked Dask array containing the forecast in \(V, T, Y, X\)
            order. The time axis must already be a single chunk so gather
            operations stay within chunk boundaries.
        stacked_timesUnix: Known source timestamps to interpolate from (monotonic
            increasing unix seconds).
        hourly_timesUnix: Desired target timestamps; must lie within the range
            spanned by ``stacked_timesUnix`` when possible.
        nearest_vars: Optional variable indices that should use the closer
            neighbor directly instead of linear blending (e.g., categorical
            flags). Can be a single index or an iterable.
        dtype: Output dtype for the interpolated array.
        fill_value: Value used for times outside the available range.
        time_axis: Axis index for time (must be 1 in this helper).
        direction_vars: Optional variable indices holding directions in degrees,
            blended along the shorter way round the circle: halfway between 350
            and 10 is 0, where a linear blend gives 180. Directions that do not
            cross north blend as before. Output is in 0 to 360.
        next_lead_vars: Optional variable indices describing the accumulation
            interval that ends at each stored time (the member bitmasks). Each
            hour takes the first stored time after it, the lead whose interval
            contains that hour, so a window of hours covers exactly its own
            intervals: with nearest neighbour, the hours just after a lead
            would carry the interval that ended at it. Hours at or after the
            last stored time have no following lead and get ``fill_value``.

    Returns:
        A dask array shaped \(V, T_new, Y, X\) with interpolated (or overridden)
        values and ``dtype``.
    """
    if arr.ndim != 4:
        raise ValueError("Expected arr with dims (V, T, Y, X).")

    VAX, TAX = 0, time_axis
    if TAX != 1:
        raise NotImplementedError("This helper assumes time_axis == 1 for (V,T,Y,X).")

    # Precompute the two neighbor‐indices and the weights
    x_a = np.array(stacked_timesUnix)
    x_b = np.array(hourly_timesUnix)

    idx = np.searchsorted(x_a, x_b) - 1
    idx0 = np.clip(idx, 0, len(x_a) - 2)
    idx1 = idx0 + 1
    w = (x_b - x_a[idx0]) / (x_a[idx1] - x_a[idx0])  # float array, shape (T_new,)

    # boolean mask of “in‐range” points
    valid = (x_b >= x_a[0]) & (x_b <= x_a[-1])  # shape (T_new,)

    T_new = len(idx0)
    if not (len(idx1) == T_new and len(w) == T_new and len(valid) == T_new):
        raise ValueError("idx0, idx1, w, and valid must all have length T_new.")

    # Each block gathers its neighbours along time, so time must be one chunk
    time_chunks = arr.chunks[TAX]
    if len(time_chunks) != 1:
        raise ValueError(
            "time axis must be a single chunk; please rechunk with ``arr.rechunk({time_axis: -1})`` "
            f"before calling (got {len(time_chunks)} chunks)."
        )

    def index_set(var_indices) -> set[int]:
        if var_indices is None:
            return set()
        if isinstance(var_indices, int):
            var_indices = [var_indices]
        indices = {int(i) for i in var_indices}
        for i in indices:
            if i < 0 or i >= arr.shape[VAX]:
                raise IndexError(
                    f"Override variable index {i} out of range for V={arr.shape[VAX]}"
                )
        return indices

    direction_set = index_set(direction_vars)
    nearest_set = index_set(nearest_vars)
    next_lead_set = index_set(next_lead_vars)

    # In the data's dtype: float64 weights would promote every float32 value to
    # float64, doubling the temporary memory, only to cast back afterwards.
    w_block = w.astype(arr.dtype)[None, :, None, None]
    invalid = ~valid
    # Closer of the two stored times, for nearest_vars
    nearest_idx = np.where(w < 0.5, idx0, idx1).astype(idx0.dtype)
    # First stored time strictly after each hour, for next_lead_vars
    following = np.searchsorted(x_a, x_b, side="right")
    no_following = following >= len(x_a)
    following_idx = np.clip(following, 0, len(x_a) - 1).astype(idx0.dtype)

    def blend_block(block, block_info=None):
        """Interpolate one (V, T, Y, X) block; overrides are applied in the
        order direction, nearest, next lead, so a later one wins."""
        var_start, var_stop = block_info[0]["array-location"][VAX]
        y0 = block[:, idx0]
        y1 = block[:, idx1]
        out = ((1 - w_block) * y0 + w_block * y1).astype(dtype, copy=False)
        out[:, invalid] = fill_value
        for offset, var in enumerate(range(var_start, var_stop)):
            if var in direction_set:
                start = y0[offset]
                shortest_arc = ((y1[offset] - start + 180.0) % 360.0) - 180.0
                out[offset] = (start + w_block[0] * shortest_arc) % 360.0
                out[offset, invalid] = fill_value
            if var in nearest_set:
                out[offset] = block[offset, nearest_idx]
                out[offset, invalid] = fill_value
            if var in next_lead_set:
                out[offset] = block[offset, following_idx]
                out[offset, no_following] = fill_value
        return out

    # One task per input block. The previous graph (two da.take gathers, a blend,
    # then slicing out the override variables and concatenating them back) was
    # fused differently depending on the process's string hash seed; in about
    # a third of processes the threaded scheduler ran every gather before any
    # blend and held both gathered copies of the blended variables at once
    # (5.8 GiB for AIGEFS, 13.7 GiB for GEFS), which OOM-killed the ingests.
    return da.map_blocks(
        blend_block,
        arr,
        chunks=(arr.chunks[VAX], (T_new,), arr.chunks[2], arr.chunks[3]),
        dtype=dtype,
        meta=np.empty((0, 0, 0, 0), dtype=dtype),
    )


def validate_stacked_time_alignment(
    stacked_times_unix: np.ndarray,
    concatenated_times_unix: np.ndarray,
    tolerance_seconds: float = 300,
) -> None:
    """Ensure concatenated stored times stay close to the expected stacked times."""
    expected_times = np.asarray(stacked_times_unix, dtype=np.float64).reshape(-1)
    actual_times = np.asarray(concatenated_times_unix, dtype=np.float64).reshape(-1)

    if expected_times.shape != actual_times.shape:
        raise ValueError(
            "Time alignment check failed due to shape mismatch: "
            f"expected {expected_times.shape}, got {actual_times.shape}."
        )

    time_deltas = np.abs(expected_times - actual_times)
    mismatched_indices = np.flatnonzero(time_deltas > tolerance_seconds)
    if mismatched_indices.size:
        first_idx = int(mismatched_indices[0])
        raise ValueError(
            "Time alignment check failed: "
            f"{mismatched_indices.size} timestamps differ by more than "
            f"{tolerance_seconds} seconds. First mismatch at index {first_idx}: "
            f"expected={expected_times[first_idx]}, "
            f"actual={actual_times[first_idx]}, "
            f"delta={time_deltas[first_idx]}."
        )


# --- Air quality helpers (NowCast & EPA AQI) ---
def calculate_nowcast_concentration(
    concentrations: np.ndarray, num_hours: int = 12
) -> np.ndarray:
    """
    Calculate the EPA NowCast weighted concentration for PM2.5 and PM10.
    The NowCast algorithm weights recent hours more heavily than older hours,
    making it more responsive to changing air quality conditions than a
    simple average.
    Args:
        concentrations: Array of concentrations with time as the first dimension.
                       Shape: (time, latitude, longitude)
        num_hours: Number of hours to use in NowCast calculation (default 12)
    Returns:
        NowCast weighted concentration array with same shape as input
    """
    if concentrations.shape[0] < 3:
        return concentrations

    hours_to_use = min(num_hours, concentrations.shape[0])
    nowcast_result = np.full_like(concentrations, np.nan)

    for t in range(concentrations.shape[0]):
        start_idx = max(0, t - hours_to_use + 1)
        window = concentrations[start_idx : t + 1]

        if window.shape[0] < 3:
            nowcast_result[t] = concentrations[t]
            continue

        with np.errstate(invalid="ignore", divide="ignore"):
            c_max = np.nanmax(window, axis=0)
            c_min = np.nanmin(window, axis=0)
            c_range = c_max - c_min
            weight_factor = np.where(
                c_max > 0, np.maximum(1 - c_range / c_max, 0.5), 0.5
            )

        num_window_hours = window.shape[0]
        weights = np.zeros_like(window)
        for i in range(num_window_hours):
            hours_ago = num_window_hours - 1 - i
            weights[i] = weight_factor**hours_ago

        with np.errstate(invalid="ignore"):
            weighted_sum = np.nansum(window * weights, axis=0)
            weight_sum = np.nansum(np.where(~np.isnan(window), weights, 0), axis=0)
            nowcast_result[t] = np.where(
                weight_sum > 0, weighted_sum / weight_sum, np.nan
            )

    return nowcast_result


def trailing_mean(conc: np.ndarray | None, window: int) -> np.ndarray | None:
    """
    Compute trailing window mean along time axis for array with shape (T, Y, X).
    If window <= 1 returns conc. Handles NaNs by using nanmean over available points.
    """
    if conc is None:
        return None
    if window is None or window <= 1:
        return conc

    T = conc.shape[0]
    out = np.full_like(conc, np.nan)
    for t in range(T):
        start = max(0, t - window + 1)
        # nanmean handles NaNs and short windows
        with np.errstate(invalid="ignore"):
            out[t] = np.nanmean(conc[start : t + 1], axis=0)
    return out


def interpolate_temporal_gaps_efficiently(
    ds_chunked, nearest_vars=None, max_gap_hours=3, time_dim="time"
):
    """
    Interpolates temporal gaps and extrapolates edges efficiently in a sparse Dask/Xarray dataset.

    Logic:
    1. Re-chunks data to be contiguous in time ('pencils').
    2. Works only on the cells that have a gap.
    3. Interpolates internal gaps (Linear by default, Nearest for specific vars).
    4. Extends short edges (Nearest neighbor / Forward & Back fill) for ALL vars.

    Gaps longer than max_gap_hours are genuinely missing and stay NaN, wherever they
    are, so the API takes those hours from another model.

    Args:
        ds_chunked (xr.Dataset): Input dataset. Must be chunked with time as a single chunk.
        nearest_vars (list): List of variable names to use 'nearest' interpolation for
                             (e.g., flags, codes). Default is 'linear' for others.
        max_gap_hours (int): Longest run of missing hours to fill, inside the series
                             or at either end; longer gaps stay missing.
        time_dim (str): Name of the time dimension.

    Returns:
        xr.Dataset: Processed dataset.
    """

    if nearest_vars is None:
        nearest_vars = []

    # Helper function applied to each Dask block
    def _interpolate_block(block, time_coords, method):
        # interpolate_na makes a Python call per cell, so pass it only the cells with
        # a gap. Most are entirely NaN (no station) or already complete.
        missing = np.isnan(block)
        has_gap = missing.any(axis=0) & ~missing.all(axis=0)
        if not has_gap.any():
            return block

        # Wrap numpy block in DataArray for convenient Xarray methods
        da_temp = xr.DataArray(
            block[:, has_gap], dims=(time_dim, "cell"), coords={time_dim: time_coords}
        )

        # 1. Interpolate Internal Gaps, leaving gaps longer than max_gap_hours alone.
        # max_gap is the distance between the valid points either side of a gap, so
        # N missing hourly steps span N + 1 hours. `limit` would be wrong here: it
        # fills the first N steps of a gap of any length.
        max_gap = max_gap_hours + 1
        if np.issubdtype(time_coords.dtype, np.datetime64):
            max_gap = np.timedelta64(max_gap, "h")
        filled = da_temp.interpolate_na(
            dim=time_dim, method=method, max_gap=max_gap, use_coordinate=True
        )

        # 2. Extend Short Edges (Nearest Neighbour)
        # The first and last known values reach the ends of the series if the gap
        # there is short. Gaps between valid values were dealt with above.
        valid = da_temp.notnull()
        before_first = valid.cumsum(time_dim) == 0
        after_last = (
            valid.isel({time_dim: slice(None, None, -1)}).cumsum(time_dim) == 0
        ).isel({time_dim: slice(None, None, -1)})
        short_edge = (before_first & (before_first.sum(time_dim) <= max_gap_hours)) | (
            after_last & (after_last.sum(time_dim) <= max_gap_hours)
        )
        filled = filled.where(~short_edge, filled.ffill(time_dim).bfill(time_dim))

        result = block.copy()
        result[:, has_gap] = filled.values
        return result

    # Function to map over every variable
    def _process_variable(da_var):
        # Skip coordinate variables or vars without time
        if time_dim not in da_var.dims:
            return da_var

        # Determine interpolation method for this specific variable
        # Default is 'linear', unless specified in nearest_vars
        interp_method = "nearest" if da_var.name in nearest_vars else "linear"

        time_coords = da_var[time_dim].values

        # dask.map_blocks lets us run the logic on every chunk in parallel
        processed_data = da_var.data.map_blocks(
            _interpolate_block,
            time_coords=time_coords,
            method=interp_method,
            dtype=da_var.dtype,
            chunks=da_var.chunks,
        )

        return da_var.copy(data=processed_data)

    # Execute
    return ds_chunked.map(_process_variable)
