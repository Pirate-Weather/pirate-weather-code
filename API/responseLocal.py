"""
Response Local Module for Pirate Weather API.

This module handles the local weather data processing and API responses.
It includes functions for reading weather data from zarr files, processing
weather forecasts, and generating API responses.
"""

import asyncio
import datetime
import functools
import logging
import os
import platform
import sys
import threading
from contextlib import asynccontextmanager

import meteorjson
import numpy as np
from astral import LocationInfo, moon
from fastapi import FastAPI, HTTPException, Request, Response
from pirateweather_translations.dynamic_loader import load_all_translations

from API.alerts import build_alerts
from API.api_utils import (
    remove_conditional_fields,
    replace_nan,
)
from API.constants.api_const import (
    API_VERSION,
    CONVERSION_FACTORS,
    COORDINATE_CONST,
    ETOPO_CONST,
    PRECIP_IDX,
    PRECIP_TYPE_DISPLAY,
    PRECIP_TYPES,
    ROUNDING_RULES,
)
from API.constants.forecast_const import (
    DATA_DAY,
    DATA_HOURLY,
    DATA_MINUTELY,
)
from API.constants.model_const import (
    AIGFS,
    CFS,
    DWD_MOSMIX,
    ECMWF,
    ECMWF_AIFS,
    ERA5,
    FORECAST_SOURCES,
    GDPS,
    GFS,
    HRDPS,
    HRRR,
    HRRR_SUBH,
    NBM,
    RRFS,
    RRFS_SUBH,
    RTMA,
    RTMA_RU,
    URMA,
)

# Project imports
from API.constants.shared_const import (
    INGEST_VERSION_STR,
    KELVIN_TO_CELSIUS,
    MISSING_DATA,
)
from API.current.metrics import (
    build_current_section,
    use_hourly_precip_for_first_minute,
)
from API.daily.builder import DailySection, build_daily_section
from API.data_inputs import prepare_aq_inputs, prepare_data_inputs
from API.forecast_sources import (
    USED_SOURCE_COLUMN,
    USED_SOURCE_KEYS,
    add_etopo_source,
    build_source_metadata,
    merge_hourly_models,
    next_update_time,
    select_used_sources,
)
from API.hourly.block import build_hourly_block
from API.io.store_reader import load_stores, watch_stores
from API.legacy.summary import (
    build_daily_summary,
    build_hourly_summary,
    build_minutely_summary,
)
from API.minutely.builder import build_minutely_block
from API.PirateDailyText import HourColumns
from API.request.grid_indexing import ZarrSources, calculate_grid_indexing
from API.request.preprocess import prepare_initial_request
from API.utils.filtering import apply_block_indices as _apply_block_indices
from API.utils.filtering import apply_blocks_param as _apply_blocks_param
from API.utils.filtering import parse_indices as _parse_indices
from API.utils.geo import get_timezone_finder, haversine_distance, is_in_north_america
from API.utils.solar import calculate_solar_times
from API.utils.time_indexing import calculate_time_indexing
from API.utils.timing import StepTimer, TimingMiddleware

Translations = load_all_translations()

lock = threading.Lock()

# Keep these for TESTING/TM_TESTING stages that still use S3
aws_access_key_id = os.environ.get("AWS_KEY", "")
aws_secret_access_key = os.environ.get("AWS_SECRET", "")
s3_bucket = os.getenv("s3_bucket", default="piratezarr2")
ingest_version = INGEST_VERSION_STR
save_type = os.getenv("save_type", default="S3")

save_dir = os.getenv("save_dir", default="/tmp")
use_etopo = str(os.getenv("use_etopo", "True")).lower() not in {"0", "false", "no"}
TIMING = str(os.environ.get("TIMING", "0")).lower() not in {"0", "false", "no"}

# Unix time to answer requests as if it were now (development only)
force_now = os.getenv("force_now") or None


def setup_logging():
    handler = logging.StreamHandler(sys.stdout)
    # include timestamp, level, logger name, module, line number, message
    fmt = "%(asctime)s %(levelname)s [%(name)s:%(module)s:%(lineno)d] %(message)s"
    handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%dT%H:%M:%S%z"))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


logger = logging.getLogger("pirate-weather-api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

setup_logging()
logger = logging.getLogger(__name__)

STAGE = os.environ.get("STAGE", "PROD")
logger.info("OS: %s Stage: %s", platform.system(), STAGE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open the model stores when a worker starts, then keep swapping in new
    versions as the sync (API/store_sync.py) publishes them."""
    stores, store_root = await load_stores(
        stage=STAGE,
        save_dir=save_dir,
        use_etopo=use_etopo,
        save_type=save_type,
        s3_bucket=s3_bucket,
        logger=logger,
    )
    app.state.stores = stores
    logger.info("Initial data load complete")
    watcher = asyncio.create_task(
        watch_stores(stores, store_root, STAGE, logger=logger)
    )
    yield
    watcher.cancel()


app = FastAPI(lifespan=lifespan)
app.add_middleware(TimingMiddleware)

lats_etopo = np.arange(
    COORDINATE_CONST["latitude_min"],
    COORDINATE_CONST["latitude_max"],
    ETOPO_CONST["lat_resolution"],
)
lons_etopo = np.arange(
    COORDINATE_CONST["longitude_min"],
    COORDINATE_CONST["longitude_offset"],
    ETOPO_CONST["lon_resolution"],
)

tf = get_timezone_finder()


def convert_data_to_celsius(
    dataOut,
    dataOut_h2,
    dataOut_hrrrh,
    dataOut_nbm,
    dataOut_gfs,
    dataOut_ecmwf,
    dataOut_rtma_ru,
    era5_merged,
    dataOut_dwd_mosmix,
    dataOut_aigfs,
    dataOut_aifs,
    dataOut_hrdps,
    dataOut_gdps,
    dataOut_urma=None,
    dataOut_rtma=None,
    dataOut_rrfs=None,
    dataOut_rrfs_6h=None,
    dataOut_rrfs_subh=None,
    dataOut_cfs=None,
):
    """
    Converts temperature, dew point, and apparent temperature from Kelvin to Celsius
    for the provided data arrays.

    Args:
        dataOut: HRRR Sub-Hourly data
        dataOut_h2: HRRR 6H data
        dataOut_hrrrh: HRRR Hourly data
        dataOut_nbm: NBM data
        dataOut_gfs: GFS data
        dataOut_ecmwf: ECMWF data
        dataOut_rtma_ru: RTMA data
        era5_merged: ERA5 data
        dataOut_dwd_mosmix: DWD MOSMIX data
        dataOut_aigfs: AIGFS data
        dataOut_aifs: ECMWF AIFS data
    """
    # Define mappings for each model: (data_array, model_indices, keys_to_convert)
    model_mappings = [
        (dataOut, HRRR_SUBH, ["temp", "dew"]),
        (dataOut_h2, HRRR, ["temp", "dew"]),
        (dataOut_hrrrh, HRRR, ["temp", "dew"]),
        (dataOut_nbm, NBM, ["temp", "dew", "apparent"]),
        (dataOut_gfs, GFS, ["temp", "dew", "apparent"]),
        (dataOut_ecmwf, ECMWF, ["temp", "dew"]),
        (dataOut_rtma_ru, RTMA_RU, ["temp", "dew"]),
        (dataOut_dwd_mosmix, DWD_MOSMIX, ["temp", "dew"]),
        (dataOut_aigfs, AIGFS, ["temp"]),
        (dataOut_aifs, ECMWF_AIFS, ["temp", "dew"]),
        (dataOut_hrdps, HRDPS, ["temp", "dew"]),
        (dataOut_gdps, GDPS, ["temp", "dew"]),
        (dataOut_urma, URMA, ["temp", "dew"]),
        (dataOut_rtma, RTMA, ["temp", "dew"]),
        (dataOut_rrfs, RRFS, ["temp", "dew"]),
        (dataOut_rrfs_6h, RRFS, ["temp", "dew"]),
        (dataOut_rrfs_subh, RRFS_SUBH, ["temp", "dew"]),
        (dataOut_cfs, CFS, ["temp", "dew"]),
    ]

    for data_array, indices_dict, keys in model_mappings:
        if isinstance(data_array, np.ndarray):
            for key in keys:
                if key in indices_dict:
                    data_array[:, indices_dict[key]] -= KELVIN_TO_CELSIUS

    # ERA5 has different keys
    if isinstance(era5_merged, np.ndarray):
        era5_merged[:, ERA5["2m_temperature"]] -= KELVIN_TO_CELSIUS
        era5_merged[:, ERA5["2m_dewpoint_temperature"]] -= KELVIN_TO_CELSIUS


def _prefer_ai_with_fallback(ai_data, base_data):
    """Prefer AI values but fall back to base model values for missing points.

    Returns the blended array and, per hour, whether the AI model and the base
    model supplied any of its values (for flags.sources).
    """
    out = np.asarray(ai_data).copy()
    missing_value_mask = out == MISSING_DATA
    missing_ai = np.isnan(out) | missing_value_mask
    ai_hours = ~missing_ai[:, 1:].all(axis=1)
    base_hours = np.zeros(len(out), dtype=bool)

    if base_data is not None:
        base = np.asarray(base_data)
        base_missing_value_mask = base == MISSING_DATA
        valid_base = np.isfinite(base) & ~base_missing_value_mask
        fallback_mask = missing_ai & valid_base
        out[fallback_mask] = base[fallback_mask]
        base_hours = fallback_mask[:, 1:].any(axis=1)

    # Preserve time column as-is and normalize remaining missing sentinels.
    out_data = out[:, 1:]
    np.putmask(out_data, out_data == MISSING_DATA, np.nan)
    return out, ai_hours, base_hours


# Hourly input stacks behind the fields time machine leaves out without
# tmextra (_FIELDS_TM_BASIC); their sources aren't listed in flags.sources
_TM_BASIC_HIDDEN_INPUTS = frozenset(
    {"nearstorm_dist", "nearstorm_dir", "uv_inputs", "error_inputs", "cape_inputs"}
)

# Distinct (location, day) pairs remembered per worker; a table is ~2 KB
SOLAR_TABLE_CACHE_SIZE = 4096


@functools.lru_cache(maxsize=SOLAR_TABLE_CACHE_SIZE)
def _solar_day_table(lat, az_lon, tz_name, base_day, daily_days, day_array_grib):
    """Sunrise, sunset, dawn, dusk and moon phase for each forecast day, in
    the ``InterSday`` layout, plus the polar day/night flags.

    The table depends only on the location and the day, so it is memoised:
    clients poll the same coordinates all day, and astral costs ~1 ms per
    request. The cached array is read-only; the sections only read it.

    Returns (InterSday, is_all_day, is_all_night).
    """
    # +1 to account for the extra 4 hours of summary
    InterSday = np.zeros(shape=(daily_days + 1, 21))
    loc = LocationInfo("name", "region", tz_name, lat, az_lon)
    day_array_grib = np.asarray(day_array_grib)

    is_all_day = False
    is_all_night = False

    for i in range(daily_days + 1):
        (
            sunrise_value,
            sunset_value,
            dawn_value,
            dusk_value,
            saw_all_day,
            saw_all_night,
        ) = calculate_solar_times(
            day_index=i,
            base_day=base_day,
            location=loc,
            day_array_grib=day_array_grib,
            latitude=lat,
        )
        InterSday[i, DATA_DAY["sunrise"]] = sunrise_value
        InterSday[i, DATA_DAY["sunset"]] = sunset_value
        InterSday[i, DATA_DAY["dawn"]] = dawn_value
        InterSday[i, DATA_DAY["dusk"]] = dusk_value
        is_all_day = is_all_day or saw_all_day
        is_all_night = is_all_night or saw_all_night

        m = moon.phase(base_day + datetime.timedelta(days=i))
        moon_phase_value = np.clip(m / 27.99, 0.0, 1.0)
        InterSday[i, DATA_DAY["moon_phase"]] = np.round(
            moon_phase_value, ROUNDING_RULES.get("moonPhase", 2)
        )

    InterSday.flags.writeable = False
    return InterSday, is_all_day, is_all_night


@app.get("/timemachine/{apikey}/{location}")
@app.get("/forecast/{apikey}/{location}")
async def PW_Forecast(
    request: Request,
    location: str,
    units: str | None = None,
    extend: str | None = None,
    exclude: str | None = None,
    include: str | None = None,
    lang: str | None = None,
    version: str | None = None,
    tmextra: str | None = None,
    apikey: str | None = None,
    icon: str | None = None,
    extraVars: str | None = None,
    blocks: str | None = None,
    daily_indices: str | None = None,
    hourly_indices: str | None = None,
    day_night_indices: str | None = None,
) -> Response:
    """
    Main entry point for the Pirate Weather API forecast.

    This function handles the entire forecast generation process:
    1. Parse request parameters and initialize variables.
    2. Initialize Zarr sources.
    3. Calculate grid indices for the requested location.
    4. Convert temperature columns to Celsius.
    5. Build source metadata.
    6. Process ETOPO elevation data.
    7. Merge hourly models onto a consistent time grid.
    8. Generate the minutely forecast section.
    9. Calculate time indices.
    10. Calculate solar times (sunrise, sunset, moon phase).
    11. Prepare data inputs from merged models.
    12. Generate the hourly forecast section.
    13. Generate the daily forecast section.
    14. Process weather alerts.
    15. Generate the current weather conditions section.
    16. Construct and return the final JSON response.

    Args:
        request: The FastAPI request object.
        location: The location string (lat,lon).
        units: Unit system (us, si, ca, uk2).
        extend: Extend hourly forecast (hourly).
        exclude: Blocks or model sources to exclude. CMC sources accept the group
            aliases ``cmc``/``cmcmodels`` or the individual names ``hrdps``,
            ``gdps``, ``geps``, and ``reps``.
        include: Blocks to include (overrides exclude).
        lang: Language for text summaries.
        version: API version.
        tmextra: Extra time machine parameters.
        apikey: The API key used for the request.
        icon: Icon set to use.
        extraVars: Extra variables to include.
        blocks: CSV allowlist of blocks to include (currently, minutely, hourly, daily,
            day_night, alerts, flags). Converted to excludes internally.
        daily_indices: CSV of non-negative integers selecting items from daily.data.
        hourly_indices: CSV of non-negative integers selecting items from hourly.data.
        day_night_indices: CSV of non-negative integers selecting items from day_night.data.

    Returns:
        Response: The complete weather forecast as JSON.
    """

    # Timing Check
    T_Start = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    timer = StepTimer(T_Start, TIMING)

    # Convert blocks allowlist to excludes (backward-compatible with existing exclude param)
    if blocks is not None:
        exclude, include = _apply_blocks_param(blocks, exclude, include)

    # Parse index filter params early so format errors are reported before heavy processing
    _indices_params = {
        "daily": (daily_indices, "daily_indices"),
        "hourly": (hourly_indices, "hourly_indices"),
        "day_night": (day_night_indices, "day_night_indices"),
    }
    parsed_indices = {
        block: _parse_indices(raw, name)
        for block, (raw, name) in _indices_params.items()
        if raw is not None
    }

    # The stores held now; a version swapped in mid-request is used from the next
    # one. CFS's store is taken here because it also sets the future-day horizon.
    stores = request.app.state.stores
    cfs_store = stores.CFS_Zarr

    # 1. Parse request parameters and initialize variables
    # This function handles all the input validation and setup
    initial = await prepare_initial_request(
        request=request,
        location=location,
        units=units,
        extend=extend,
        exclude=exclude,
        include=include,
        lang=lang,
        version=version,
        tmextra=tmextra,
        icon=icon,
        extraVars=extraVars,
        tf=tf,
        translations=Translations,
        timing_enabled=TIMING,
        force_now=force_now,
        logger=logger,
        start_time=T_Start,
        cfs_store=cfs_store,
    )

    lat = initial.lat
    lon_IN = initial.lon_in
    lon = initial.lon
    az_Lon = initial.az_lon
    nowTime = initial.now_time
    utcTime = initial.utc_time
    timeMachine = initial.time_machine
    futureDay = initial.future_day
    # Time Machine and future requests (#689) return one local day: hourly from
    # local midnight, a single daily point, and summaries of the requested
    # day(s) midnight to midnight (#711). A future day is still a forecast, so
    # the grid reads, sources, hourly and current fields stay those of a
    # forecast (timeMachine).
    singleDay = timeMachine or futureDay
    loc_tag = initial.loc_tag
    timing_tracker = initial.timing_tracker
    tz_offset = initial.tz_offset
    tz_name = initial.tz_name
    loc_name = initial.loc_name
    icon = initial.icon
    translation = initial.translation
    version = initial.version
    tmExtra = initial.tm_extra
    extraVars = initial.extra_vars
    exCurrently = initial.ex_currently
    exMinutely = initial.ex_minutely
    exHourly = initial.ex_hourly
    exDaily = initial.ex_daily
    exFlags = initial.ex_flags
    exAlerts = initial.ex_alerts
    exNBM = initial.ex_nbm
    exHRRR = initial.ex_hrrr
    exGEFS = initial.ex_gefs
    exGFS = initial.ex_gfs
    exURMA = initial.ex_urma
    exRTMA = initial.ex_rtma
    exRTMA_RU = initial.ex_rtma_ru
    exECMWF = initial.ex_ecmwf
    exDWD_MOSMIX = initial.ex_dwd_mosmix
    exAIGEFS = initial.ex_aigefs
    exAIGFS = initial.ex_aigfs
    exAIFS = initial.ex_aifs
    incAIModels = initial.inc_aimodels
    incRRFS = initial.inc_rrfs
    exRAQDPS = initial.ex_raqdps
    exSILAM = initial.ex_silam
    # RDAQA only feeds the version 2 air-quality fields, so version 1 requests
    # skip its read.
    exRDAQA = int(initial.ex_rdaqa or version < 2)
    exLIBREWXR = initial.ex_librewxr
    exHRDPS = initial.ex_hrdps
    exGDPS = initial.ex_gdps
    exGEPS = initial.ex_geps
    exREPS = initial.ex_reps
    exCFS = initial.ex_cfs
    incAirQualityDetails = initial.inc_airqualitydetails
    inc_day_night = initial.inc_day_night
    summaryText = initial.summary_text
    unitSystem = initial.unit_system
    aqiSystem = initial.aqi_system
    windUnit = initial.wind_unit
    prepIntensityUnit = initial.prep_intensity_unit
    prepAccumUnit = initial.prep_accum_unit
    tempUnits = initial.temp_units
    visUnits = initial.vis_units
    humidUnit = initial.humid_unit
    elevUnit = initial.elev_unit
    weather = initial.weather
    localTZ = initial.local_tz
    baseTime = initial.base_time
    baseHour = initial.base_hour
    baseDay = initial.base_day
    baseDayUTC = initial.base_day_utc
    baseDayUTC_Grib = initial.base_day_utc_grib
    daily_days = initial.daily_days
    ouputHours = initial.output_hours
    ouputDays = initial.output_days
    minute_array_grib = initial.minute_array_grib
    _ = initial.inter_tminute
    InterPminute = initial.inter_pminute
    InterPhour = initial.inter_phour
    hour_array_grib = initial.hour_array_grib
    hour_array = initial.hour_array
    day_array_grib = initial.day_array_grib
    numHours = initial.num_hours
    readWMOAlerts = initial.read_wmo_alerts

    HRRR_Merged = None
    NBM_Merged = None
    GFS_Merged = None
    ECMWF_Merged = None
    GEFS_Merged = None
    HRDPS_Merged = None
    GDPS_Merged = None
    GEPS_Merged = None
    REPS_Merged = None
    DWD_MOSMIX_Merged = None

    timer.log("### HRRR Start ###")

    # 2. Initialize Zarr sources
    dwd_mosmix_stations = stores.DWD_MOSMIX_Stations
    zarr_sources = ZarrSources(
        subh=stores.SubH_Zarr,
        hrrr_6h=stores.HRRR_6H_Zarr,
        hrrr=stores.HRRR_Zarr,
        nbm=stores.NBM_Zarr,
        gfs=stores.GFS_Zarr,
        urma=stores.URMA_Zarr,
        rtma=stores.RTMA_Zarr,
        ecmwf=stores.ECMWF_Zarr,
        gefs=stores.GEFS_Zarr,
        hrdps=stores.HRDPS_Zarr,
        gdps=stores.GDPS_Zarr,
        geps=stores.GEPS_Zarr,
        reps=stores.REPS_Zarr,
        rtma_ru=stores.RTMA_RU_Zarr,
        wmo_alerts=stores.WMO_Alerts_Zarr,
        era5_data=stores.ERA5_Data,
        dwd_mosmix=stores.DWD_MOSMIX_Zarr,
        librewxr=stores.LibreWXR_Zarr,
        aigfs=stores.AIGFS_Zarr,
        aigefs=stores.AIGEFS_Zarr,
        ecmwf_aifs=stores.ECMWF_AIFS_Zarr,
        raqdps=stores.RAQDPS_Zarr,
        silam=stores.SILAM_Zarr,
        rdaqa=stores.RDAQA_Zarr,
        raqdps_lat_lon=stores.RAQDPS_LatLon,
        rrfs=stores.RRFS_Zarr,
        rrfs_6h=stores.RRFS_6H_Zarr,
        rrfs_subh=stores.RRFS_SubH_Zarr,
        rrfs_na=stores.RRFS_NA_Zarr,
        rrfs_na_6h=stores.RRFS_NA_6H_Zarr,
        cfs=cfs_store,
    )

    # 3. Calculate grid indices for the requested location to retrieve data from Zarr stores
    # This determines which grid points in the model data correspond to the user's lat/lon
    # The result contains raw data arrays from each model for the specific location
    grid_result = await calculate_grid_indexing(
        lat=lat,
        lon=lon,
        az_lon=az_Lon,
        utc_time=utcTime,
        now_time=nowTime,
        time_machine=timeMachine,
        ex_hrrr=exHRRR,
        ex_nbm=exNBM,
        ex_gfs=exGFS,
        ex_urma=exURMA,
        ex_rtma=exRTMA,
        ex_ecmwf=exECMWF,
        ex_gefs=exGEFS,
        ex_rtma_ru=exRTMA_RU,
        ex_dwd_mosmix=exDWD_MOSMIX,
        ex_aigfs=exAIGFS,
        ex_aigefs=exAIGEFS,
        ex_aifs=exAIFS,
        ex_hrdps=exHRDPS,
        ex_gdps=exGDPS,
        ex_geps=exGEPS,
        ex_reps=exREPS,
        ex_raqdps=exRAQDPS,
        ex_silam=exSILAM,
        ex_rdaqa=exRDAQA,
        ex_librewxr=exLIBREWXR,
        inc_aimodels=incAIModels,
        inc_rrfs=incRRFS,
        future_day=futureDay,
        ex_cfs=exCFS,
        read_wmo_alerts=readWMOAlerts,
        base_day_utc=baseDayUTC,
        num_hours=numHours,
        zarr_sources=zarr_sources,
        weather=weather,
        timing_start=T_Start,
        timing_enabled=TIMING,
        logger=logger,
    )

    dataOut = grid_result.dataOut
    dataOut_h2 = grid_result.dataOut_h2
    dataOut_hrrrh = grid_result.dataOut_hrrrh
    dataOut_nbm = grid_result.dataOut_nbm
    dataOut_gfs = grid_result.dataOut_gfs
    dataOut_urma = grid_result.dataOut_urma
    dataOut_rtma = grid_result.dataOut_rtma
    dataOut_ecmwf = grid_result.dataOut_ecmwf
    dataOut_gefs = grid_result.dataOut_gefs
    dataOut_hrdps = grid_result.dataOut_hrdps
    dataOut_gdps = grid_result.dataOut_gdps
    dataOut_geps = grid_result.dataOut_geps
    dataOut_reps = grid_result.dataOut_reps
    dataOut_rtma_ru = grid_result.dataOut_rtma_ru
    dataOut_dwd_mosmix = grid_result.dataOut_dwd_mosmix
    dataOut_aigfs = grid_result.dataOut_aigfs
    dataOut_aigefs = grid_result.dataOut_aigefs
    dataOut_aifs = grid_result.dataOut_aifs
    WMO_alertDat = grid_result.WMO_alertDat
    dataOut_raqdps = grid_result.dataOut_raqdps
    dataOut_silam = grid_result.dataOut_silam
    dataOut_rdaqa = grid_result.dataOut_rdaqa
    dataOut_rrfs = grid_result.dataOut_rrfs
    dataOut_rrfs_6h = grid_result.dataOut_rrfs_6h
    dataOut_rrfs_subh = grid_result.dataOut_rrfs_subh
    dataOut_cfs = grid_result.dataOut_cfs

    ERA5_MERGED = grid_result.era5_merged

    # 4. Convert temperature columns to Celsius based on model index
    # This ensures all temperature data is in a consistent unit (Celsius) before further processing
    # Different models may provide data in Kelvin or other units
    convert_data_to_celsius(
        dataOut,
        dataOut_h2,
        dataOut_hrrrh,
        dataOut_nbm,
        dataOut_gfs,
        dataOut_ecmwf,
        dataOut_rtma_ru,
        ERA5_MERGED,
        dataOut_dwd_mosmix,
        dataOut_aigfs,
        dataOut_aifs,
        dataOut_hrdps,
        dataOut_gdps,
        dataOut_urma,
        dataOut_rtma,
        dataOut_rrfs=dataOut_rrfs,
        dataOut_rrfs_6h=dataOut_rrfs_6h,
        dataOut_rrfs_subh=dataOut_rrfs_subh,
        dataOut_cfs=dataOut_cfs,
    )

    # 5. Build metadata about the data sources used for this forecast
    # This includes information about which models were used and their timestamps
    source_metadata = build_source_metadata(
        grid_result=grid_result,
        era5_merged=ERA5_MERGED,
        use_etopo=use_etopo,
        time_machine=timeMachine,
    )

    # Convert temperature columns to Celsius based on model index

    timer.log("### Sources Start ###")

    timer.log("### ETOPO Start ###")

    # 6. Process ETOPO elevation data
    ## ELEVATION
    abslat = np.abs(lats_etopo - lat)
    abslon = np.abs(lons_etopo - az_Lon)
    y_p_etopo = np.argmin(abslat)
    x_p_etopo = np.argmin(abslon)

    if use_etopo and stores.ETOPO_f is not None:
        ETOPO = int(await stores.ETOPO_f[y_p_etopo, x_p_etopo].read())
    else:
        ETOPO = 0

    ETOPO = max(ETOPO, 0)

    if use_etopo:
        # Add elevation data to the metadata if ETOPO is enabled
        add_etopo_source(
            metadata=source_metadata,
            x_idx=x_p_etopo,
            y_idx=y_p_etopo,
            lat_val=lats_etopo[y_p_etopo],
            lon_val=lons_etopo[x_p_etopo],
        )

    # Timing Check
    timer.log("Base Times")

    # Hour row of the requested time.
    # From timestamps: subtracting two times in one ZoneInfo would compare their
    # wall clocks, an hour out on a DST change day.
    requestedHourOffset = (baseHour.timestamp() - baseDay.timestamp()) / 3600
    # Number of hours to start at
    if singleDay:
        baseTimeOffset = 0
    else:
        baseTimeOffset = requestedHourOffset

    # 7. Merge hourly models onto a consistent time grid, starting from midnight on the requested day
    # Note that baseTime is the requested time, in TZ aware datetime format
    # This combines data from multiple weather models (HRRR, GFS, etc.) to create a unified forecast
    # It handles prioritizing higher-resolution models (like HRRR) where available
    merge_result = merge_hourly_models(
        metadata=source_metadata,
        num_hours=numHours,
        base_day_utc_grib=baseDayUTC_Grib,
        data_hrrrh=dataOut_hrrrh if isinstance(dataOut_hrrrh, np.ndarray) else None,
        data_h2=dataOut_h2 if isinstance(dataOut_h2, np.ndarray) else None,
        data_nbm=dataOut_nbm if isinstance(dataOut_nbm, np.ndarray) else None,
        data_gfs=dataOut_gfs if isinstance(dataOut_gfs, np.ndarray) else None,
        data_urma=dataOut_urma if isinstance(dataOut_urma, np.ndarray) else None,
        data_rtma=dataOut_rtma if isinstance(dataOut_rtma, np.ndarray) else None,
        urma_min_timestamp=(nowTime - datetime.timedelta(days=10))
        .replace(tzinfo=datetime.UTC)
        .timestamp(),
        data_ecmwf=dataOut_ecmwf if isinstance(dataOut_ecmwf, np.ndarray) else None,
        data_gefs=dataOut_gefs if isinstance(dataOut_gefs, np.ndarray) else None,
        data_hrdps=dataOut_hrdps if isinstance(dataOut_hrdps, np.ndarray) else None,
        data_gdps=dataOut_gdps if isinstance(dataOut_gdps, np.ndarray) else None,
        data_geps=dataOut_geps if isinstance(dataOut_geps, np.ndarray) else None,
        data_reps=dataOut_reps if isinstance(dataOut_reps, np.ndarray) else None,
        data_dwd_mosmix=dataOut_dwd_mosmix
        if isinstance(dataOut_dwd_mosmix, np.ndarray)
        else None,
        data_aigfs=dataOut_aigfs if isinstance(dataOut_aigfs, np.ndarray) else None,
        data_aigefs=dataOut_aigefs if isinstance(dataOut_aigefs, np.ndarray) else None,
        data_aifs=dataOut_aifs if isinstance(dataOut_aifs, np.ndarray) else None,
        logger=logger,
        loc_tag=loc_tag,
        data_rrfs=dataOut_rrfs if isinstance(dataOut_rrfs, np.ndarray) else None,
        data_rrfs_6h=dataOut_rrfs_6h
        if isinstance(dataOut_rrfs_6h, np.ndarray)
        else None,
        rrfs_grid=grid_result.rrfs_grid,
        data_cfs=dataOut_cfs if isinstance(dataOut_cfs, np.ndarray) else None,
    )

    HRRR_Merged = merge_result.hrrr
    # RRFS (include=rrfs only) comes first in every element's priority order
    RRFS_Merged = merge_result.rrfs
    NBM_Merged = merge_result.nbm
    GFS_Merged = merge_result.gfs
    # URMA, with the hourly RTMA filling what it lacks: one grid, so one cell. Each
    # is in source_times only if it supplied an hour itself.
    URMA_Merged = merge_result.urma
    for analysis in ("urma", "rtma"):
        if analysis in source_metadata.source_times:
            source_metadata.source_idx[analysis] = {
                "x": int(grid_result.x_urma),
                "y": int(grid_result.y_urma),
                "lat": round(float(grid_result.urma_lat), 2),
                "lon": round(((float(grid_result.urma_lon) + 180) % 360) - 180, 2),
            }
    ECMWF_Merged = merge_result.ecmwf
    GEFS_Merged = merge_result.gefs
    HRDPS_Merged = merge_result.hrdps
    GDPS_Merged = merge_result.gdps
    GEPS_Merged = merge_result.geps
    REPS_Merged = merge_result.reps
    DWD_MOSMIX_Merged = merge_result.dwd_mosmix
    is_na = is_in_north_america(lat, lon_IN)
    # include=aimodels merges each AI model into the array of the model it
    # stands in for, under that model's name; the hours each supplied decide
    # which of the two flags.sources lists ({key: (ai name, ai hours, base hours)})
    ai_blends = {}
    if merge_result.urma_blend is not None:
        # Not an AI model, but the same case: RTMA hours in URMA's array
        ai_blends["urma"] = merge_result.urma_blend
    if incAIModels:
        if is_na:
            if merge_result.aigfs is not None:
                GFS_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aigfs, GFS_Merged
                )
                ai_blends["gfs"] = ("aigfs", *blend_hours)
                if "gfs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("gfs")
            elif merge_result.aifs is not None:
                # AIGFS excluded/unavailable in NA: fall back to AIFS
                ECMWF_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aifs, ECMWF_Merged
                )
                ai_blends["ecmwf_ifs"] = ("ecmwf_aifs", *blend_hours)
                if "ecmwf_ifs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("ecmwf_ifs")
            if merge_result.aigefs is not None:
                GEFS_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aigefs, GEFS_Merged
                )
                ai_blends["gefs"] = ("aigefs", *blend_hours)
                if "gefs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("gefs")
        else:
            if merge_result.aifs is not None:
                ECMWF_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aifs, ECMWF_Merged
                )
                ai_blends["ecmwf_ifs"] = ("ecmwf_aifs", *blend_hours)
                if "ecmwf_ifs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("ecmwf_ifs")
            elif merge_result.aigfs is not None:
                # AIFS excluded/unavailable outside NA: fall back to AIGFS
                GFS_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aigfs, GFS_Merged
                )
                ai_blends["gfs"] = ("aigfs", *blend_hours)
                if "gfs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("gfs")
            if merge_result.aigefs is not None:
                GEFS_Merged, *blend_hours = _prefer_ai_with_fallback(
                    merge_result.aigefs, GEFS_Merged
                )
                ai_blends["gefs"] = ("aigefs", *blend_hours)
                if "gefs" not in merge_result.metadata.source_list:
                    merge_result.metadata.source_list.append("gefs")
    sourceList = merge_result.metadata.source_list
    sourceTimes = merge_result.metadata.source_times
    sourceIDX = merge_result.metadata.source_idx

    # Validate that at least one forecast model source is available.
    # RTMA-RU, hrrrsubh, librewxr and etopo provide only current/elevation data, not forecasts.
    # If all forecast sources are excluded or unavailable, return a 400 error.
    if not any(src in sourceList for src in FORECAST_SOURCES):
        raise HTTPException(
            status_code=400,
            detail=(
                "No forecast model sources are available for this request. "
                "At least one forecast model must not be excluded."
            ),
        )

    # Version 2 flags list only the sources that supplied a returned value
    # (#554). Each selection marks the source it took: the hourly block per hour
    # in used_hours, the minutely, currently and daily member-share selections in
    # their sets. sourceList stays every source read, which the blocks branch on.
    if version >= 2 and exFlags != 1:
        used_hours = np.zeros((numHours, len(USED_SOURCE_KEYS)), dtype=bool)
        minutely_used = set()
        current_used = set()
        daily_used = set()
    else:
        used_hours = minutely_used = current_used = daily_used = None

    # 8. Generate the minutely forecast section (precipitation intensity, etc.)
    # This uses high-resolution data (like HRRR sub-hourly) to provide minute-by-minute precipitation forecasts
    with timing_tracker.track("Minutely block"):
        (
            InterPminute,
            _,
            minuteItems,
            minuteItems_si,
            maxPchance,
            pTypesText,
            pTypesIcon,
            hrrrSubHInterpolation,
            rrfsSubHInterpolation,
        ) = build_minutely_block(
            minute_array_grib=minute_array_grib,
            source_list=sourceList,
            hrrr_subh_data=dataOut if isinstance(dataOut, np.ndarray) else None,
            librewxr_data=grid_result.dataOut_librewxr
            if isinstance(grid_result.dataOut_librewxr, np.ndarray)
            else None,
            hrrr_merged=HRRR_Merged
            if ("hrrr_0-18" in sourceList and "hrrr_18-48" in sourceList)
            else None,
            rrfs_subh_data=dataOut_rrfs_subh
            if "rrfssubh" in sourceList and isinstance(dataOut_rrfs_subh, np.ndarray)
            else None,
            rrfs_merged=RRFS_Merged,
            nbm_data=dataOut_nbm if "nbm" in sourceList else None,
            dwd_mosmix_data=DWD_MOSMIX_Merged if "dwd_mosmix" in sourceList else None,
            gefs_data=GEFS_Merged if "gefs" in sourceList else None,
            gfs_data=GFS_Merged if "gfs" in sourceList else None,
            ecmwf_data=ECMWF_Merged if "ecmwf_ifs" in sourceList else None,
            era5_data=ERA5_MERGED if isinstance(ERA5_MERGED, np.ndarray) else None,
            gdps_data=GDPS_Merged if "gdps" in sourceList else None,
            geps_data=GEPS_Merged if "geps" in sourceList else None,
            reps_data=REPS_Merged if "reps" in sourceList else None,
            prep_intensity_unit=prepIntensityUnit,
            version=version,
            lat=lat,
            lon=lon_IN,
            prioritize_ai_models=bool(incAIModels),
            used_sources=minutely_used,
        )
    minuteRainIntensity = InterPminute[:, DATA_MINUTELY["rain_intensity"]]
    minuteSnowIntensity = InterPminute[:, DATA_MINUTELY["snow_intensity"]]
    minuteSleetIntensity = InterPminute[:, DATA_MINUTELY["ice_intensity"]]

    # Compute minute-level presence flags for the current hour from maxPchance
    try:
        minute_presence = {
            "has_rain": bool(np.any(maxPchance == PRECIP_IDX["rain"])),
            "has_snow": bool(np.any(maxPchance == PRECIP_IDX["snow"])),
            "has_ice": bool(
                np.any(
                    (maxPchance == PRECIP_IDX["ice"])
                    | (maxPchance == PRECIP_IDX["sleet"])
                )
            ),
        }
    except (KeyError, TypeError, ValueError):
        minute_presence = {"has_rain": False, "has_snow": False, "has_ice": False}

    # Timing Check
    timer.log("Array start")

    InterPhour[:, DATA_HOURLY["time"]] = hour_array_grib

    # 9. Calculate time indices to align data with the requested time zone and intervals
    # This ensures that the forecast data corresponds to the correct local time for the user
    time_indexing = calculate_time_indexing(
        base_time=baseTime,
        local_tz=localTZ,
        hour_array_grib=hour_array_grib,
        time_machine=singleDay,
        daily_days=daily_days,
        existing_day_array_grib=day_array_grib,
    )

    day_array_grib = time_indexing.day_array_grib
    day_array_6am_grib = time_indexing.day_array_6am_grib
    day_array_6pm_grib = time_indexing.day_array_6pm_grib
    hourlyDayIndex = time_indexing.hourly_day_index
    hourlyDay6amIndex = time_indexing.hourly_day_6am_index
    hourlyHighIndex = time_indexing.hourly_high_index
    hourlyLowIndex = time_indexing.hourly_low_index
    hourlyHalfDayIndex = time_indexing.hourly_half_day_index
    hourlyHalfNightIndex = time_indexing.hourly_half_night_index

    # Timing Check
    timer.log("Sunrise start")

    # 10. Sunrise, sunset, dawn, dusk and moon phase for each day in the
    # forecast (day/night cycles of the icons and text), memoised per
    # location and day. The polar fallback only looks at the forecast days.
    InterSday, is_all_day, is_all_night = _solar_day_table(
        lat,
        az_Lon,
        tz_name,
        baseDay,
        daily_days,
        tuple(day_array_grib[: daily_days + 1].tolist()),
    )

    # 11. Extract and prepare specific weather variables (temperature, wind, etc.) from the merged model data
    # This step pulls out the relevant data arrays for each weather variable from the merged dataset
    inputs = prepare_data_inputs(
        source_list=sourceList,
        nbm_merged=NBM_Merged,
        hrrr_merged=HRRR_Merged,
        rrfs_merged=RRFS_Merged,
        dwd_mosmix_merged=DWD_MOSMIX_Merged,
        ecmwf_merged=ECMWF_Merged,
        gefs_merged=GEFS_Merged,
        gfs_merged=GFS_Merged,
        urma_merged=URMA_Merged,
        rtma_merged=merge_result.rtma,
        era5_merged=ERA5_MERGED,
        extra_vars=extraVars,
        num_hours=numHours,
        lat=lat,
        lon=lon,
        prioritize_ai_models=bool(incAIModels),
        hrdps_merged=HRDPS_Merged,
        reps_merged=REPS_Merged,
        gdps_merged=GDPS_Merged,
        geps_merged=GEPS_Merged,
        cfs_merged=merge_result.cfs,
    )

    InterThour_inputs = inputs["InterThour_inputs"]
    prcipIntensity_inputs = inputs["prcipIntensity_inputs"]
    prcipProbability_inputs = inputs["prcipProbability_inputs"]
    prcipType_inputs = inputs["prcipType_inputs"]
    temperature_inputs = inputs["temperature_inputs"]
    dew_inputs = inputs["dew_inputs"]
    humidity_inputs = inputs["humidity_inputs"]
    pressure_inputs = inputs["pressure_inputs"]
    wind_inputs = inputs["wind_inputs"]
    gust_inputs = inputs["gust_inputs"]
    bearing_inputs = inputs["bearing_inputs"]
    cloud_inputs = inputs["cloud_inputs"]
    uv_inputs = inputs["uv_inputs"]
    vis_inputs = inputs["vis_inputs"]
    ozone_inputs = inputs["ozone_inputs"]
    smoke_inputs = inputs["smoke_inputs"]
    accum_inputs = inputs["accum_inputs"]
    nearstorm_inputs = inputs["nearstorm_inputs"]
    station_pressure_inputs = inputs["station_pressure_inputs"]
    era5_rain_intensity = inputs["era5_rain_intensity"]
    era5_snow_water_equivalent = inputs["era5_snow_water_equivalent"]
    fire_inputs = inputs["fire_inputs"]
    feels_like_inputs = inputs["feels_like_inputs"]
    solar_inputs = inputs["solar_inputs"]
    cape_inputs = inputs["cape_inputs"]
    error_inputs = inputs["error_inputs"]
    lifted_index_inputs = inputs["lifted_index_inputs"]
    vertical_velocity_inputs = inputs["vertical_velocity_inputs"]
    convective_inhibition_inputs = inputs["convective_inhibition_inputs"]
    k_index_inputs = inputs["k_index_inputs"]

    # Prepare air-quality concentration arrays (RDAQA / RAQDPS / SILAM)
    aq_inputs = prepare_aq_inputs(
        num_hours=numHours,
        dataOut_raqdps=dataOut_raqdps,
        dataOut_silam=dataOut_silam,
        hour_array_grib=hour_array_grib,
        dataOut_rdaqa=dataOut_rdaqa,
        with_hour_sources=used_hours is not None,
    )

    # Extend smoke_inputs with SILAM PM_FRP_column as a lower-priority fallback
    # (RRFS then HRRR smoke win when available; SILAM fire smoke fills NaN gaps).
    silam_smoke_frp = aq_inputs.get("smoke_frp")
    input_sources = inputs["input_sources"]
    if silam_smoke_frp is not None and not np.all(np.isnan(silam_smoke_frp)):
        if input_sources["smoke_inputs"]:
            smoke_inputs = np.column_stack(
                [smoke_inputs, silam_smoke_frp.reshape(-1, 1)]
            )
        else:
            # Without RRFS or HRRR smoke the stack is one all-NaN placeholder
            # column, which SILAM replaces (the same values, a column per source)
            smoke_inputs = silam_smoke_frp.reshape(-1, 1)
        input_sources["smoke_inputs"] += (USED_SOURCE_COLUMN["silam"],)
    if used_hours is not None:
        # Time machine without tmextra doesn't return these hourly fields, so
        # the sources they come from don't count for flags.sources
        if timeMachine and not tmExtra:
            input_sources = {
                name: sources
                for name, sources in input_sources.items()
                if name not in _TM_BASIC_HIDDEN_INPUTS
            }
        # Hourly air quality (version 2): RDAQA for the analysed past hours,
        # RAQDPS for the rest, SILAM filling the gaps of both
        for aq_source, aq_hours in aq_inputs["hour_sources"].items():
            used_hours[: len(aq_hours), USED_SOURCE_COLUMN[aq_source]] |= aq_hours

    # The hourly response objects and their text are only needed for the hours
    # returned. The legacy summaries (no summary text) take the most common text
    # over every hour, and a single-day request returns the grid from its first
    # hour, so those build them all.
    if singleDay or not summaryText:
        hourly_display_hours = None
    elif exHourly == 1:
        hourly_display_hours = range(0)
    else:
        hourly_display_hours = range(
            int(baseTimeOffset), int(baseTimeOffset) + ouputHours
        )

    # This constructs the hourly forecast objects, applying unit conversions and formatting
    with timing_tracker.track("Hourly block"):
        (
            hourList,
            hourList_si,
            hourIconList,
            hourTextList,
            dayZeroRain,
            dayZeroSnow,
            dayZeroIce,
            _,
            PTypeHour,
            _,
            InterPhour,
        ) = build_hourly_block(
            source_list=sourceList,
            InterPhour=InterPhour,
            hour_array_grib=hour_array_grib,
            hour_array=hour_array,
            InterSday=InterSday,
            hourlyDayIndex=hourlyDayIndex,
            baseTimeOffset=baseTimeOffset,
            # A future day's currentDay* totals run from local midnight to the
            # requested hour, as today's run to the current hour.
            currentHourOffset=requestedHourOffset,
            timeMachine=timeMachine,
            tmExtra=tmExtra,
            prepIntensityUnit=prepIntensityUnit,
            prepAccumUnit=prepAccumUnit,
            windUnit=windUnit,
            visUnits=visUnits,
            tempUnits=tempUnits,
            humidUnit=humidUnit,
            extraVars=extraVars,
            summaryText=summaryText,
            icon=icon,
            translation=translation,
            unitSystem=unitSystem,
            aqiSystem=aqiSystem,
            is_all_night=is_all_night,
            tz_name=tz_name,
            InterThour_inputs=InterThour_inputs,
            prcipIntensity_inputs=prcipIntensity_inputs,
            prcipProbability_inputs=prcipProbability_inputs,
            prcipType_inputs=prcipType_inputs,
            temperature_inputs=temperature_inputs,
            dew_inputs=dew_inputs,
            humidity_inputs=humidity_inputs,
            pressure_inputs=pressure_inputs,
            wind_inputs=wind_inputs,
            gust_inputs=gust_inputs,
            bearing_inputs=bearing_inputs,
            cloud_inputs=cloud_inputs,
            uv_inputs=uv_inputs,
            vis_inputs=vis_inputs,
            ozone_inputs=ozone_inputs,
            smoke_inputs=smoke_inputs,
            accum_inputs=accum_inputs,
            nearstorm_inputs=nearstorm_inputs,
            station_pressure_inputs=station_pressure_inputs,
            era5_rain_intensity=era5_rain_intensity,
            era5_snow_water_equivalent=era5_snow_water_equivalent,
            fire_inputs=fire_inputs,
            feels_like_inputs=feels_like_inputs,
            solar_inputs=solar_inputs,
            cape_inputs=cape_inputs,
            error_inputs=error_inputs,
            lifted_index_inputs=lifted_index_inputs,
            vertical_velocity_inputs=vertical_velocity_inputs,
            convective_inhibition_inputs=convective_inhibition_inputs,
            k_index_inputs=k_index_inputs,
            aq_inputs=aq_inputs,
            inc_airqualitydetails=incAirQualityDetails,
            minute_presence=minute_presence,
            urma_hour_mask=(
                np.isfinite(URMA_Merged[:, URMA["temp"]])
                | np.isfinite(URMA_Merged[:, URMA["humidity"]])
                | np.isfinite(URMA_Merged[:, URMA["wind_u"]])
                | np.isfinite(URMA_Merged[:, URMA["wind_v"]])
            )
            if URMA_Merged is not None
            else None,
            version=version,
            display_hours=hourly_display_hours,
            input_sources=input_sources,
            used_hours=used_hours,
            ensemble_precip_rates=inputs["ensemble_precip_rates"],
        )

    pTypeMap = np.array(
        [
            PRECIP_TYPES["none"],
            PRECIP_TYPES["snow"],
            PRECIP_TYPES["ice"],
            PRECIP_TYPES["sleet"],
            PRECIP_TYPES["rain"],
            PRECIP_TYPES["mixed"],
        ]
    )
    pTextMap = np.array(
        [
            PRECIP_TYPE_DISPLAY["none"],
            PRECIP_TYPE_DISPLAY["snow"],
            PRECIP_TYPE_DISPLAY["ice"],
            PRECIP_TYPE_DISPLAY["sleet"],
            PRECIP_TYPE_DISPLAY["rain"],
            PRECIP_TYPE_DISPLAY["mixed"],
        ]
    )

    # The daily section only feeds the daily and day_night blocks. The condition is
    # select_used_sources' own, so flags.sources counts the same selections.
    need_daily = exDaily != 1 or (inc_day_night == 1 and not timeMachine)

    # The daily, half-day and next-24-hour summaries each aggregate a window
    # of the same hours; their values and per-hour flags are gathered once.
    # The legacy summaries (no summary text) don't aggregate hours.
    hour_columns = (
        HourColumns.from_interphour(InterPhour, hour_array_grib, PTypeHour)
        if summaryText and (need_daily or exHourly != 1)
        else None
    )

    # 13. Generate the daily forecast section
    # This aggregates hourly data to create daily summaries (high/low temps, total precip, etc.)
    daily_section = DailySection([], [], [], [], [])
    with timing_tracker.track("Daily block"):
        if need_daily:
            daily_section = build_daily_section(
                InterPhour=InterPhour,
                hourlyDayIndex=hourlyDayIndex,
                hourlyDay6amIndex=hourlyDay6amIndex,
                hourlyHalfDayIndex=hourlyHalfDayIndex,
                hourlyHalfNightIndex=hourlyHalfNightIndex,
                hourlyHighIndex=hourlyHighIndex,
                hourlyLowIndex=hourlyLowIndex,
                daily_days=daily_days,
                prepAccumUnit=prepAccumUnit,
                prepIntensityUnit=prepIntensityUnit,
                windUnit=windUnit,
                visUnits=visUnits,
                tempUnits=tempUnits,
                extraVars=extraVars,
                summaryText=summaryText,
                translation=translation,
                is_all_night=is_all_night,
                is_all_day=is_all_day,
                tz_name=tz_name,
                icon=icon,
                unitSystem=unitSystem,
                version=version,
                timeMachine=timeMachine,
                tmExtra=tmExtra,
                day_array_grib=day_array_grib,
                day_array_6am_grib=day_array_6am_grib,
                day_array_6pm_grib=day_array_6pm_grib,
                InterSday=InterSday,
                hourList_si=hourList_si,
                pTypeMap=pTypeMap,
                pTextMap=pTextMap,
                logger=logger,
                loc_tag=loc_tag,
                aq_inputs=aq_inputs,
                inc_airqualitydetails=incAirQualityDetails,
                include_day_night=inc_day_night == 1 and not singleDay,
                hour_columns=hour_columns,
                current_hour_time=None
                if singleDay
                else int(hour_array_grib[int(baseTimeOffset)]),
                precip_member_masks=inputs["precip_member_masks"],
                used_sources=daily_used,
                singleDay=singleDay,
            )
    dayList = daily_section.day_list
    dayList_si = daily_section.day_list_si
    dayIconList = daily_section.day_icon_list
    dayTextList = daily_section.day_text_list
    day_night_list = daily_section.day_night_list

    # Timing Check
    timer.log("Alert Start")

    # 14. Process weather alerts for the location
    # This checks for active weather alerts from NWS or WMO sources
    alertList = build_alerts(
        time_machine=timeMachine,
        ex_alerts=exAlerts,
        lat=lat,
        az_lon=az_Lon,
        nws_alerts_zarr=stores.NWS_Alerts_Zarr,
        wmo_alert_data=WMO_alertDat,
        read_wmo_alerts=readWMOAlerts,
        logger=logger,
        loc_tag=loc_tag,
    )

    # 15. Generate the current weather conditions section
    # This builds the 'currently' block of the API response, representing the weather right now
    # The minutely summary falls back to the current icon
    current_section = None
    with timing_tracker.track("Current block"):
        if exCurrently != 1 or exMinutely != 1:
            if futureDay:
                # A future day's `currently` takes its precipitation from the hourly
                # row of the hour holding the requested time, not the first minute
                # (see use_hourly_precip_for_first_minute).
                requested_hour_row = int(requestedHourOffset)
                use_hourly_precip_for_first_minute(
                    InterPminute,
                    minuteItems,
                    InterPhour,
                    hourList[requested_hour_row],
                    requested_hour_row,
                )
                if current_used is not None:
                    # The minutely selections no longer reach the response (a
                    # future day has no minutely block, and its first minute is now
                    # the hourly row), so flags.sources (#554) takes the sources of
                    # that row's precipitation instead.
                    minutely_used.clear()
                    for name in (
                        "prcipIntensity_inputs",
                        "prcipProbability_inputs",
                        "error_inputs",
                    ):
                        row = inputs[name][requested_hour_row]
                        columns = input_sources.get(name)
                        finite = np.flatnonzero(np.isfinite(row))
                        if columns and finite.size:
                            current_used.add(USED_SOURCE_KEYS[columns[finite[0]]])
            current_section = build_current_section(
                sourceList=sourceList,
                hour_array_grib=hour_array_grib,
                minute_array_grib=minute_array_grib,
                InterPminute=InterPminute,
                minuteItems=minuteItems,
                minuteRainIntensity=minuteRainIntensity,
                minuteSnowIntensity=minuteSnowIntensity,
                minuteSleetIntensity=minuteSleetIntensity,
                InterSday=InterSday,
                dayZeroRain=dayZeroRain,
                dayZeroSnow=dayZeroSnow,
                dayZeroIce=dayZeroIce,
                prepAccumUnit=prepAccumUnit,
                prepIntensityUnit=prepIntensityUnit,
                windUnit=windUnit,
                visUnits=visUnits,
                tempUnits=tempUnits,
                humidUnit=humidUnit,
                extraVars=extraVars,
                summaryText=summaryText,
                translation=translation,
                icon=icon,
                unitSystem=unitSystem,
                aqiSystem=aqiSystem,
                version=version,
                timeMachine=timeMachine,
                tmExtra=tmExtra,
                lat=lat,
                lon_IN=lon_IN,
                tz_name=tz_name,
                tz_offset=tz_offset,
                ETOPO=ETOPO,
                elevUnit=elevUnit,
                dataOut_rtma_ru=dataOut_rtma_ru,
                hrrrSubHInterpolation=hrrrSubHInterpolation,
                HRRR_Merged=HRRR_Merged,
                rrfsSubHInterpolation=rrfsSubHInterpolation,
                RRFS_Merged=RRFS_Merged,
                NBM_Merged=NBM_Merged,
                DWD_MOSMIX_Merged=DWD_MOSMIX_Merged,
                ECMWF_Merged=ECMWF_Merged,
                GFS_Merged=GFS_Merged,
                URMA_Merged=URMA_Merged,
                ERA5_MERGED=ERA5_MERGED,
                HRDPS_Merged=HRDPS_Merged,
                GDPS_Merged=GDPS_Merged,
                CFS_Merged=merge_result.cfs,
                librewxr_data=grid_result.dataOut_librewxr
                if "librewxr" in sourceList
                and isinstance(grid_result.dataOut_librewxr, np.ndarray)
                else None,
                librewxr_lightning_time=grid_result.librewxrLightningTime,
                logger=logger,
                loc_tag=loc_tag,
                include_currently=exCurrently != 1,
                prioritize_ai_models=bool(incAIModels),
                aq_inputs=aq_inputs,
                inc_airqualitydetails=incAirQualityDetails,
                used_sources=current_used,
            )
    ### RETURN ###
    # 16. Construct and return the final JSON response

    # Timing Check
    timer.log("Return Time")
    returnOBJ = {}

    returnOBJ["latitude"] = round(float(lat), 4)
    returnOBJ["longitude"] = round(float(lon_IN), 4)
    returnOBJ["timezone"] = str(tz_name)
    returnOBJ["offset"] = float(tz_offset / 60)
    returnOBJ["elevation"] = int(round(float(ETOPO * elevUnit), 0))

    if exCurrently != 1:
        filtered_currently = remove_conditional_fields(
            current_section.currently,
            version,
            timeMachine,
            tmExtra,
            inc_airqualitydetails=incAirQualityDetails,
        )
        returnOBJ["currently"] = dict(filtered_currently)

    if exMinutely != 1:
        returnOBJ["minutely"] = {}
        minute_summary, minute_icon = build_minutely_summary(
            summary_text=summaryText,
            translation=translation,
            minute_items_si=minuteItems_si,
            current_icon=current_section.currently.get("icon", ""),
            icon=icon,
            max_p_chance=maxPchance,
            p_types_text=pTypesText,
            p_types_icon=pTypesIcon,
            logger=logger,
            loc_tag=loc_tag,
        )
        filtered_minuteItems = remove_conditional_fields(
            minuteItems,
            version,
            timeMachine,
            tmExtra,
            inc_airqualitydetails=incAirQualityDetails,
        )

        returnOBJ["minutely"]["summary"] = minute_summary
        returnOBJ["minutely"]["icon"] = minute_icon
        returnOBJ["minutely"]["data"] = filtered_minuteItems

    if exHourly != 1:
        returnOBJ["hourly"] = {}
        # Compute int conversion once for reuse
        base_time_offset_int = int(baseTimeOffset)
        hour_summary, hour_icon = build_hourly_summary(
            summary_text=summaryText,
            translation=translation,
            hour_list_si=hourList_si,
            is_all_night=is_all_night,
            tz_name=tz_name,
            icon=icon,
            unit_system=unitSystem,
            hour_text_list=hourTextList,
            hour_icon_list=hourIconList,
            time_machine=singleDay,
            base_time_offset_int=base_time_offset_int,
            day_array_grib=day_array_grib,
            logger=logger,
            loc_tag=loc_tag,
            hour_columns=hour_columns,
        )
        if singleDay:
            output_hourList = hourList[0:ouputHours]
        else:
            output_hourList = hourList[
                base_time_offset_int : base_time_offset_int + ouputHours
            ]
        returnOBJ["hourly"]["summary"] = hour_summary
        returnOBJ["hourly"]["icon"] = hour_icon
        returnOBJ["hourly"]["data"] = remove_conditional_fields(
            output_hourList,
            version,
            timeMachine,
            tmExtra,
            inc_airqualitydetails=incAirQualityDetails,
        )

    if inc_day_night == 1 and not singleDay:
        returnOBJ["day_night"] = {}
        filtered_day_night_list = remove_conditional_fields(
            day_night_list,
            version,
            timeMachine,
            tmExtra,
            inc_airqualitydetails=incAirQualityDetails,
        )
        returnOBJ["day_night"]["data"] = filtered_day_night_list[0 : (ouputDays * 2)]

    if exDaily != 1:
        returnOBJ["daily"] = {}
        # Summarise only the days daily.data returns: a Time Machine request
        # with more hours than days (days=1&hours=48) backs its grid with the
        # extra days, which daily.summary must not describe. A forecast's
        # day list is already its returned days.
        daily_summary, daily_icon = build_daily_summary(
            summary_text=summaryText,
            translation=translation,
            day_list_si=dayList_si[0:ouputDays],
            tz_name=tz_name,
            unit_system=unitSystem,
            icon=icon,
            day_text_list=dayTextList[0:ouputDays],
            day_icon_list=dayIconList[0:ouputDays],
            time_machine=singleDay,
            logger=logger,
            loc_tag=loc_tag,
        )
        filtered_dayList = remove_conditional_fields(
            dayList,
            version,
            timeMachine,
            tmExtra,
            inc_airqualitydetails=incAirQualityDetails,
        )
        returnOBJ["daily"]["summary"] = daily_summary
        returnOBJ["daily"]["icon"] = daily_icon

        returnOBJ["daily"]["data"] = filtered_dayList[0:ouputDays]

    if exAlerts != 1:
        returnOBJ["alerts"] = alertList

    # Timing Check
    timer.log("Final Time")

    if exFlags != 1:
        returnOBJ["flags"] = {}
        if used_hours is not None:
            select_used_sources(
                merge_result.metadata,
                used_hours,
                ai_blends=ai_blends,
                minutely_used=minutely_used,
                current_used=current_used,
                daily_used=daily_used,
                ex_currently=exCurrently == 1,
                ex_minutely=exMinutely == 1,
                ex_hourly=exHourly == 1,
                ex_daily=exDaily == 1,
                day_night=inc_day_night == 1 and not timeMachine,
                time_machine=timeMachine,
                base_time_offset=int(baseTimeOffset),
                current_rows=current_section.hour_rows if current_section else [],
                output_hours=ouputHours,
                rrfs_grid=grid_result.rrfs_grid,
            )
            returnOBJ["flags"]["sources"] = merge_result.metadata.used_sources
            returnOBJ["flags"]["sourceTimes"] = merge_result.metadata.used_source_times
            if not timeMachine:
                # When the data behind this response should next refresh (#668)
                next_update = next_update_time(
                    merge_result.metadata,
                    nowTime.replace(tzinfo=datetime.UTC).timestamp(),
                )
                if next_update is not None:
                    returnOBJ["flags"]["nextUpdate"] = next_update
        else:
            # "urma" is also the key the RTMA hours are read under; list it only
            # when URMA itself supplied an hour
            returnOBJ["flags"]["sources"] = [
                source
                for source in sourceList
                if source != "urma" or "urma" in sourceTimes
            ]
            returnOBJ["flags"]["sourceTimes"] = sourceTimes

        # Calculate distance to nearest station if stations are available
        nearest_station_distance = -999  # Default value when no stations available
        if (
            dwd_mosmix_stations is not None
            and grid_result.x_dwd is not None
            and grid_result.y_dwd is not None
            and "dwd_mosmix" in sourceList
        ):
            grid_key = (int(grid_result.y_dwd), int(grid_result.x_dwd))
            stations_at_grid = dwd_mosmix_stations.get(grid_key, [])
            if stations_at_grid:
                # Calculate distance to each station and find the minimum
                # Performance: Use a generator expression with min() for efficiency
                distances = (
                    haversine_distance(lat, lon_IN, station["lat"], station["lon"])
                    for station in stations_at_grid
                    if station.get("lat") is not None and station.get("lon") is not None
                )
                try:
                    min_distance = min(
                        distances
                    )  # in kilometers (haversine_distance returns km)

                    # Determine output units: miles for 'us' and 'uk2', otherwise km
                    units_key = (unitSystem or "").lower()
                    if units_key in ("us", "uk"):
                        # Convert kilometers to miles using shared constant
                        km_to_miles = CONVERSION_FACTORS.get("km_to_miles", 0.621371)
                        distance_out = min_distance * km_to_miles
                    else:
                        distance_out = min_distance

                    # Return as float rounded to two decimal places
                    nearest_station_distance = round(distance_out, 2)
                except ValueError:
                    # No valid stations with coordinates
                    pass

        returnOBJ["flags"]["nearest-station"] = nearest_station_distance
        returnOBJ["flags"]["units"] = unitSystem
        returnOBJ["flags"]["version"] = API_VERSION
        if version >= 2:
            returnOBJ["flags"]["sourceIDX"] = sourceIDX
            returnOBJ["flags"]["processTime"] = (
                datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - T_Start
            ).microseconds
            returnOBJ["flags"]["ingestVersion"] = ingest_version
            # Return the approx location names, if they are found
            returnOBJ["flags"]["nearestCity"] = loc_name.get("city") or None
            returnOBJ["flags"]["nearestCountry"] = loc_name.get("country") or None
            returnOBJ["flags"]["nearestSubNational"] = loc_name.get("state") or None

            # Add DWD MOSMIX stations for this grid cell (if available)
            if (
                dwd_mosmix_stations is not None
                and grid_result.x_dwd is not None
                and grid_result.y_dwd is not None
                and "dwd_mosmix" in sourceList
            ):
                grid_key = (int(grid_result.y_dwd), int(grid_result.x_dwd))
                stations_at_grid = dwd_mosmix_stations.get(grid_key, [])
                if stations_at_grid:
                    returnOBJ["flags"]["sourceIDX"]["dwd_mosmix"] = {
                        "stations": stations_at_grid
                    }

    # Timing Check
    timer.log("Flags Time")

    # Apply index filtering as the final response-shaping step
    for block_name, indices in parsed_indices.items():
        _apply_block_indices(returnOBJ, block_name, indices)

    # Replace all MISSING_DATA with -999
    returnOBJ = replace_nan(returnOBJ, -999)

    timer.log("Replace NaN Time")

    # meteorjson (Trail of Bits' patched fork of orjson 3.13, used because the
    # orjson CVEs disclosed in December 2026 have no upstream fix) writes the
    # same JSON as FastAPI's default (pydantic) serializer at about a third of
    # the cost; OPT_SERIALIZE_NUMPY covers any numpy scalars. The fork is only
    # maintained until 2027-05-31, so this needs a permanent replacement by then.
    body = meteorjson.dumps(returnOBJ, option=meteorjson.OPT_SERIALIZE_NUMPY)

    handler_ms = (
        datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - T_Start
    ).total_seconds() * 1000

    return Response(
        content=body,
        media_type="application/json",
        headers={
            "X-Node-ID": platform.node(),
            "X-Handler-Time": f"{handler_ms:.1f}",
            "X-Response-Time": str(handler_ms),
            "Cache-Control": "max-age=900, must-revalidate",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
