"""Helpers for early request processing in the forecast handler."""

from __future__ import annotations

import datetime
import logging
import math
import os
import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import numpy as np
import reverse_geocode
from fastapi import HTTPException, Request
from timezonefinder import TimezoneFinder

from API.constants.api_const import (
    COORDINATE_CONST,
    FUTURE_FORECAST_MAX_HOURS,
    TIME_MACHINE_CONST,
)
from API.constants.shared_const import KELVIN_TO_CELSIUS
from API.constants.unit_const import country_units
from API.hourly.builder import initialize_time_grids
from API.io.store_reader import ModelStore, WeatherParallel
from API.request.grid_indexing import cfs_last_time
from API.utils.geo import get_offset
from API.utils.offline_geocode import geocode_city_country
from API.utils.timing import TimingTracker

SECONDS_PER_HOUR = 3600
RELATIVE_TIME_UNITS = {"s": 1, "h": 3600, "d": 86400}

# reverse_geocode builds its city KD-tree on the first lookup (~0.4 s). Build it
# when the worker starts so requests can call it directly: a lookup then takes
# ~20 us, less than handing it to a thread (~120 us).
reverse_geocode.get((0.0, 0.0))


def parse_request_time(
    time_str: str,
    now_time: datetime.datetime,
    lat: float,
    az_lon: float,
    tf: TimezoneFinder,
) -> datetime.datetime:
    """
    Parse the time string from the request URL.

    Handles:
    - Unix timestamps (positive and negative)
    - Relative time (seconds offset from now, capped at 25 hours in the past)
    - Relative negative time with unit suffixes (s, h, d)
    - ISO 8601 strings (with and without timezone)
    - Local time strings (requires timezone lookup)
    """
    if len(time_str) >= 64:
        raise HTTPException(status_code=400, detail="Invalid Time Specification")

    relative_match = re.fullmatch(r"(-\d+(?:\.\d+)?)([shdSHD])", time_str)
    if relative_match:
        val = float(relative_match.group(1))
        unit = relative_match.group(2).lower()
        return now_time + datetime.timedelta(seconds=val * RELATIVE_TIME_UNITS[unit])

    if time_str.lstrip("-+").isnumeric():
        val = float(time_str)
        if val > 0 or val < TIME_MACHINE_CONST["very_negative_threshold"]:
            return datetime.datetime.fromtimestamp(val, datetime.UTC).replace(
                tzinfo=None
            )
        elif val < 0:
            return now_time + datetime.timedelta(seconds=val)

    # Try parsing as ISO format
    try:
        utc_time = datetime.datetime.strptime(time_str, "%Y-%m-%dT%H:%M:%S%z")
        return utc_time.replace(tzinfo=None)
    except (ValueError, TypeError):
        pass

    try:
        utc_time = datetime.datetime.strptime(time_str, "%Y-%m-%dT%H:%M:%S%Z")
        return utc_time.replace(tzinfo=None)
    except (ValueError, TypeError):
        pass

    try:
        local_time = datetime.datetime.strptime(time_str, "%Y-%m-%dT%H:%M:%S")
        tz_offset_loc_in = {
            "lat": lat,
            "lng": az_lon,
            "utc_time": local_time,
            "tf": tf,
        }
        tz_offset_in, _ = get_offset(**tz_offset_loc_in)
        return local_time - datetime.timedelta(minutes=tz_offset_in)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(
            status_code=400, detail="Invalid Time Specification"
        ) from exc


@dataclass
class InitialRequestContext:
    """Container for the light-weight request processing stage."""

    lat: float
    lon_in: float
    lon: float
    az_lon: float
    now_time: datetime.datetime
    utc_time: datetime.datetime
    time_machine: bool
    future_day: bool
    stage: str
    loc_tag: str
    timing_tracker: TimingTracker
    tz_offset: float
    tz_name: ZoneInfo
    tz_req: str
    loc_name: dict[str, str]
    icon: str
    translation: dict
    extend_flag: int
    version: float
    tm_extra: bool
    exclude_params: str
    include_params: str
    extra_vars: list[str]
    ex_currently: int
    ex_minutely: int
    ex_hourly: int
    ex_daily: int
    ex_flags: int
    ex_alerts: int
    ex_nbm: int
    ex_hrrr: int
    ex_gefs: int
    ex_gfs: int
    ex_urma: int
    ex_rtma: int
    ex_rtma_ru: int
    ex_ecmwf: int
    ex_dwd_mosmix: int
    ex_aigefs: int
    ex_aigfs: int
    ex_aifs: int
    ex_raqdps: int
    ex_silam: int
    ex_rdaqa: int
    ex_librewxr: int
    ex_hrdps: int
    ex_gdps: int
    ex_geps: int
    ex_reps: int
    ex_cfs: int
    inc_day_night: int
    inc_aimodels: int
    inc_rrfs: int
    inc_airqualitydetails: int
    summary_text: bool
    unit_system: str
    aqi_system: str
    wind_unit: float
    prep_intensity_unit: float
    prep_accum_unit: float
    temp_units: float
    vis_units: float
    humid_unit: float
    elev_unit: float
    read_wmo_alerts: bool
    weather: WeatherParallel
    local_tz: ZoneInfo
    base_time: datetime.datetime
    base_hour: datetime.datetime
    base_day: datetime.datetime
    base_day_utc: datetime.datetime
    base_day_utc_grib: int
    daily_days: int
    daily_day_hours: int
    output_hours: int
    output_days: int
    minute_array_grib: np.ndarray
    minute_array: np.ndarray
    inter_tminute: np.ndarray
    inter_pminute: np.ndarray
    inter_phour: np.ndarray
    hour_array_grib: np.ndarray
    hour_array: np.ndarray
    day_array_grib: np.ndarray
    num_hours: int


def _parse_location(location: str):
    """
    Parse the location string from the request.

    Args:
        location: Location string (lat,lon).

    Returns:
        Tuple containing latitude, input longitude, longitude (0-360),
        azimuthal longitude (-180-180), and location request parts.

    Raises:
        HTTPException: If location format is invalid or coordinates are out of bounds.
    """
    location_req = [part.strip() for part in location.split(",")]
    try:
        lat = float(location_req[0])
        lon_in = float(location_req[1])
    except (ValueError, IndexError):
        if len(location_req) not in {2, 3}:
            raise HTTPException(
                status_code=400, detail="Invalid Location Specification"
            )
        lat, lon_in = geocode_city_country(location_req[0], location_req[1])
        location_req = [str(lat), str(lon_in), *location_req[2:]]

    lon = lon_in % COORDINATE_CONST["longitude_max"]  # 0-360
    az_lon = (
        (lon + COORDINATE_CONST["longitude_offset"]) % COORDINATE_CONST["longitude_max"]
    ) - COORDINATE_CONST["longitude_offset"]  # -180-180

    if (lon_in < COORDINATE_CONST["longitude_min"]) or (
        lon > COORDINATE_CONST["longitude_max"]
    ):
        raise HTTPException(status_code=400, detail="Invalid Longitude")
    if (lat < COORDINATE_CONST["latitude_min"]) or (
        lat > COORDINATE_CONST["latitude_max"]
    ):
        raise HTTPException(status_code=400, detail="Invalid Latitude")

    return lat, lon_in, lon, az_lon, location_req


def _validate_time(
    request: Request,
    location_req: list[str],
    now_time: datetime.datetime,
    lat: float,
    az_lon: float,
    tf: TimezoneFinder,
    stage: str,
    timing_enabled: bool,
    logger: logging.Logger,
):
    """
    Validate and parse the requested time.

    Args:
        request: FastAPI request object.
        location_req: Location request parts.
        now_time: Current time.
        lat: Latitude.
        az_lon: Azimuthal longitude.
        tf: TimezoneFinder instance.
        stage: Deployment stage.
        timing_enabled: Whether timing is enabled.
        logger: Logger instance.

    Returns:
        Tuple containing UTC time, the time machine flag and the future day flag.

    Raises:
        HTTPException: If time specification is invalid or out of allowed range.
    """
    if len(location_req) == 2:
        if stage == "TIMEMACHINE":
            raise HTTPException(status_code=400, detail="Missing Time Specification")
        utc_time = now_time
    elif len(location_req) == 3:
        utc_time = parse_request_time(location_req[2], now_time, lat, az_lon, tf)
    else:
        raise HTTPException(
            status_code=400, detail="Invalid Time or Location Specification"
        )

    time_machine = False
    future_day = False
    if (now_time - utc_time) > datetime.timedelta(hours=25):
        if (
            ("localhost" in str(request.url))
            or ("timemachine" in str(request.url))
            or ("127.0.0.1" in str(request.url))
            or ("dev" in str(request.url))
        ):
            time_machine = True
        else:
            raise HTTPException(
                status_code=400,
                detail="Requested Time is in the Past. Please Use Timemachine.",
            )
    elif now_time < utc_time:
        if (utc_time - now_time) < datetime.timedelta(hours=1):
            utc_time = now_time
        else:
            # As Dark Sky did, a future time returns the forecast for that local
            # day. The horizon is checked once the local day is known.
            future_day = True
    elif (now_time - utc_time) < datetime.timedelta(
        hours=TIME_MACHINE_CONST["threshold_hours"]
    ) and "timemachine" in str(request.url):
        time_machine = True
        if timing_enabled:
            logger.debug("Near term timemachine request")
            logger.debug(now_time - utc_time)

    return utc_time, time_machine, future_day


def _setup_units(units: str | None, loc_name: dict[str, str]):
    unit_system = "us"
    unit_config = {
        "wind_unit": 2.234,
        "prep_intensity_unit": 0.0394,
        "prep_accum_unit": 0.0394,
        "temp_units": 0,
        "vis_units": 0.00062137,
        "humid_unit": 0.01,
        "elev_unit": 3.28084,
    }

    if units:
        if units == "auto":
            unit_system = country_units.get(loc_name["country_code"], "us").lower()
        else:
            unit_system = units[0:2]

        unit_overrides = {
            "ca": {
                "wind_unit": 3.600,
                "prep_intensity_unit": 1,
                "prep_accum_unit": 0.1,
                "temp_units": KELVIN_TO_CELSIUS,
                "vis_units": 0.001,
                "elev_unit": 1,
            },
            "uk": {
                "wind_unit": 2.234,
                "prep_intensity_unit": 1,
                "prep_accum_unit": 0.1,
                "temp_units": KELVIN_TO_CELSIUS,
                "vis_units": 0.00062137,
                "elev_unit": 1,
            },
            "si": {
                "wind_unit": 1,
                "prep_intensity_unit": 1,
                "prep_accum_unit": 0.1,
                "temp_units": KELVIN_TO_CELSIUS,
                "vis_units": 0.001,
                "elev_unit": 1,
            },
        }

        if unit_system in unit_overrides:
            unit_config.update(unit_overrides[unit_system])
        else:
            unit_system = "us"

    return unit_system, unit_config


def _parse_timemachine_range(
    request: Request, time_machine: bool
) -> tuple[int, int, int]:
    """Parse and validate optional timemachine days/hours query parameters.

    Returns:
        tuple[int, int, int]: (requested_days, requested_hours, grid_days)
            requested_days controls daily/day_night output length.
            requested_hours controls hourly output length.
            grid_days ensures enough backing data is loaded for hourly slicing.
    """
    if not time_machine:
        return 1, 24, 1

    raw_days = request.query_params.get("days")
    if raw_days is None:
        days = 1
    else:
        try:
            days = int(raw_days)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid days parameter. Expected an integer between 1 and "
                    f"{TIME_MACHINE_CONST['max_days']}."
                ),
            ) from exc

        if days < 1 or days > TIME_MACHINE_CONST["max_days"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid days parameter. Expected an integer between 1 and "
                    f"{TIME_MACHINE_CONST['max_days']}."
                ),
            )

    max_hours = TIME_MACHINE_CONST["max_days"] * 24
    raw_hours = request.query_params.get("hours")
    if raw_hours is None:
        hours = days * 24
    else:
        try:
            hours = int(raw_hours)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid hours parameter. Expected an integer between 1 and "
                    f"{max_hours}."
                ),
            ) from exc

        if hours < 1 or hours > max_hours:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Invalid hours parameter. Expected an integer between 1 and "
                    f"{max_hours}."
                ),
            )

    grid_days = max(days, math.ceil(hours / 24))

    return days, hours, grid_days


def _parse_parameters(
    exclude: str | None,
    include: str | None,
    extraVars: str | None,
    now_time: datetime.datetime,
    utc_time: datetime.datetime,
    time_machine: bool,
    future_day: bool,
    tm_extra: bool,
):
    exclude_params = exclude or ""
    include_params = include or ""
    excluded = {
        item.strip().lower() for item in exclude_params.split(",") if item.strip()
    }
    included = {
        item.strip().lower() for item in include_params.split(",") if item.strip()
    }
    extra_vars = extraVars.split(",") if extraVars else []

    ex_currently = int("currently" in exclude_params)
    ex_minutely = int("minutely" in exclude_params)
    ex_hourly = int("hourly" in exclude_params)
    ex_daily = int("daily" in exclude_params)
    ex_flags = int("flags" in exclude_params)
    ex_alerts = int("alerts" in exclude_params)
    ex_nbm = int("nbm" in exclude_params)
    ex_hrrr = int("hrrr" in exclude_params)
    # Whole tokens: "aigefs" and "aigfs" contain these names but are other models
    ex_gefs = int("gefs" in excluded)
    ex_gfs = int("gfs" in excluded)
    ex_urma = int("urma" in excluded)
    # The hourly RTMA; "rtma_ru" contains the name but is another model
    ex_rtma = int("rtma" in excluded)
    ex_rtma_ru = int("rtma_ru" in exclude_params)
    ex_ecmwf = int("ecmwf_ifs" in exclude_params)
    ex_dwd_mosmix = int("dwd_mosmix" in exclude_params)
    ex_aigefs = int("aigefs" in exclude_params)
    ex_aigfs = int("aigfs" in exclude_params)
    ex_aifs = int("ecmwf_aifs" in exclude_params)
    ex_raqdps = int("raqdps" in exclude_params)
    ex_silam = int("silam" in exclude_params)
    ex_rdaqa = int("rdaqa" in exclude_params)
    ex_librewxr = int("librewxr" in exclude_params)
    exclude_cmc = bool({"cmc", "cmcmodels"} & excluded)
    ex_hrdps = int(exclude_cmc or "hrdps" in excluded)
    ex_gdps = int(exclude_cmc or "gdps" in excluded)
    ex_geps = int(exclude_cmc or "geps" in excluded)
    ex_reps = int(exclude_cmc or "reps" in excluded)
    ex_cfs = int("cfs" in excluded)
    summary_text = "summary" not in exclude_params
    inc_day_night = int("day_night_forecast" in include_params)
    inc_aimodels = int("aimodels" in included)
    # include=rrfs reads RRFS (NOAA's planned HRRR replacement) and puts it
    # first in every element's priority order; without it RRFS is never read.
    inc_rrfs = int("rrfs" in included)
    inc_airqualitydetails = int("airqualitydetails" in include_params)

    if inc_aimodels:
        ex_hrdps = 1
        ex_gdps = 1
        ex_geps = 1
        ex_reps = 1

    if (now_time - utc_time) > datetime.timedelta(hours=25):
        ex_nbm = 1
        ex_alerts = 1
        ex_hrrr = 1
        inc_rrfs = 0
        ex_gefs = 1
        ex_rtma_ru = 1
        ex_ecmwf = 1
        ex_dwd_mosmix = 1
        ex_librewxr = 1

    read_wmo_alerts = not (time_machine or future_day or ex_alerts == 1)

    if time_machine and not tm_extra:
        ex_minutely = 1
    if time_machine:
        ex_alerts = 1
        # RRFS stores keep no history
        inc_rrfs = 0
        ex_dwd_mosmix = 1
        ex_librewxr = 1
    if future_day:
        # A future day has no minute-by-minute nowcast, and alerts are for now.
        # RTMA-RU (an analysis) and LibreWXR (a radar nowcast) describe the
        # present, not the requested time.
        ex_minutely = 1
        ex_alerts = 1
        ex_rtma_ru = 1
        ex_librewxr = 1

    return (
        exclude_params,
        include_params,
        extra_vars,
        ex_currently,
        ex_minutely,
        ex_hourly,
        ex_daily,
        ex_flags,
        ex_alerts,
        ex_nbm,
        ex_hrrr,
        ex_gefs,
        ex_gfs,
        ex_rtma_ru,
        ex_ecmwf,
        ex_dwd_mosmix,
        ex_aigefs,
        ex_aigfs,
        ex_aifs,
        ex_raqdps,
        ex_silam,
        summary_text,
        inc_day_night,
        inc_aimodels,
        inc_airqualitydetails,
        read_wmo_alerts,
        ex_hrdps,
        ex_gdps,
        ex_geps,
        ex_reps,
        ex_urma,
        ex_rtma,
        ex_librewxr,
        inc_rrfs,
        ex_cfs,
        ex_rdaqa,
    )


def _setup_time_grids(
    single_day: bool,
    extend_flag: int,
    base_time: datetime.datetime,
    base_day: datetime.datetime,
    local_tz: ZoneInfo,
    timemachine_days: int = 1,
    timemachine_output_hours: int = 24,
):
    if single_day:
        daily_days = timemachine_days
        daily_day_hours = 1
        output_hours = timemachine_output_hours
        output_days = min(timemachine_days, TIME_MACHINE_CONST["max_days"])
    else:
        daily_days = 8
        # Hours past the end of the last day: the last 6am-6am daily summary
        # and 6pm-6am night run until 6am on the following day, plus one hour
        # for when the clocks fall back during the forecast (the grid is a
        # fixed number of UTC hours).
        daily_day_hours = 7
        output_hours = 168 if extend_flag else 48
        output_days = 8

    (
        minute_array_grib,
        minute_array,
        inter_tminute,
        inter_pminute,
        inter_phour,
        hour_array_grib,
        hour_array,
        day_array_grib,
    ) = initialize_time_grids(
        base_time=base_time,
        base_day=base_day,
        daily_days=daily_days,
        daily_day_hours=daily_day_hours,
        local_tz=local_tz,
    )

    return (
        daily_days,
        daily_day_hours,
        output_hours,
        output_days,
        minute_array_grib,
        minute_array,
        inter_tminute,
        inter_pminute,
        inter_phour,
        hour_array_grib,
        hour_array,
        day_array_grib,
    )


async def prepare_initial_request(
    *,
    request: Request,
    location: str,
    units: str | None,
    extend: str | None,
    exclude: str | None,
    include: str | None,
    lang: str | None,
    version: str | None,
    tmextra: str | None,
    icon: str | None,
    extraVars: str | None,
    tf: TimezoneFinder,
    translations: dict,
    timing_enabled: bool,
    force_now: str | bool | None,
    logger: logging.Logger,
    start_time: datetime.datetime,
    cfs_store: ModelStore | None = None,
) -> InitialRequestContext:
    """
    Run the initial request parsing and time grid setup.

    This function orchestrates the parsing of request parameters, validation
    of location and time, setup of units and flags, and initialization of
    time grids for the forecast.

    Args:
        request: FastAPI request object.
        location: Location string.
        units: Unit system.
        extend: Extend flag.
        exclude: Exclude parameters.
        include: Include parameters.
        lang: Language code.
        version: API version.
        tmextra: Time machine extra flag.
        icon: Icon set.
        extraVars: Extra variables.
        tf: TimezoneFinder instance.
        translations: Translations dictionary.
        timing_enabled: Whether timing is enabled.
        force_now: Forced current time.
        logger: Logger instance.
        start_time: Request start time.
        cfs_store: The loaded CFS store, which sets how far ahead a future
            day can be (only its in-memory times are used).

    Returns:
        InitialRequestContext object containing processed request data.
    """
    stage = os.environ.get("STAGE", "PROD")

    if not force_now:
        now_time = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    else:
        now_time = datetime.datetime.fromtimestamp(
            int(force_now), datetime.UTC
        ).replace(tzinfo=None)
        logger.info("Forced Current Time to:")
        logger.info(now_time)

    lat, lon_in, lon, az_lon, location_req = _parse_location(location)

    loc_tag = f"[loc={lat:.4f},{az_lon:.4f}]"
    timing_tracker = TimingTracker(
        logger=logger,
        enabled=timing_enabled,
        prefix=f"{loc_tag} ",
    )

    utc_time, time_machine, future_day = _validate_time(
        request,
        location_req,
        now_time,
        lat,
        az_lon,
        tf,
        stage,
        timing_enabled,
        logger,
    )

    if not lang:
        lang = "en"

    if icon != "pirate":
        icon = "darksky"

    if lang not in translations:
        raise HTTPException(status_code=400, detail="Language Not Supported")

    translation = translations[lang]

    if timing_enabled:
        logger.debug("Request process time")
        logger.debug(
            datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - start_time
        )

    tz_offset_loc = {"lat": lat, "lng": az_lon, "utc_time": utc_time, "tf": tf}
    tz_offset, tz_name = get_offset(**tz_offset_loc)
    tz_req = tz_name.key
    loc_name = reverse_geocode.get((lat, az_lon))
    timemachine_days, timemachine_hours, timemachine_grid_days = (
        _parse_timemachine_range(request, time_machine)
    )

    extend_flag = 0 if not extend else int(extend == "hourly")
    version_val = float(version) if version else 1.0
    tm_extra = bool(tmextra)

    (
        exclude_params,
        include_params,
        extra_vars,
        ex_currently,
        ex_minutely,
        ex_hourly,
        ex_daily,
        ex_flags,
        ex_alerts,
        ex_nbm,
        ex_hrrr,
        ex_gefs,
        ex_gfs,
        ex_rtma_ru,
        ex_ecmwf,
        ex_dwd_mosmix,
        ex_aigefs,
        ex_aigfs,
        ex_aifs,
        ex_raqdps,
        ex_silam,
        summary_text,
        inc_day_night,
        inc_aimodels,
        inc_airqualitydetails,
        read_wmo_alerts,
        ex_hrdps,
        ex_gdps,
        ex_geps,
        ex_reps,
        ex_urma,
        ex_rtma,
        ex_librewxr,
        inc_rrfs,
        ex_cfs,
        ex_rdaqa,
    ) = _parse_parameters(
        exclude,
        include,
        extraVars,
        now_time,
        utc_time,
        time_machine,
        future_day,
        tm_extra,
    )

    unit_system, unit_config = _setup_units(units, loc_name)

    # Parse aqiunits override: ca → AQHI, us → EPA, eu → CAQI, uk → DAQI, hk → HK_AQHI, ie → AQIH, il → Israel AQI, id → ISPU, cn → China AQI, my → API, vn → VN_AQI.
    # Falls back to the unit-based AQI system when the value is absent or invalid.
    _VALID_AQI_UNITS = {
        "ca",
        "us",
        "eu",
        "uk",
        "hk",
        "ie",
        "il",
        "id",
        "cn",
        "my",
        "vn",
    }
    _AQI_UNITS_MAP = {
        "ca": "ca",
        "us": "us",
        "eu": "si",
        "uk": "uk",
        "hk": "hk",
        "ie": "ie",
        "il": "il",
        "id": "id",
        "cn": "cn",
        "my": "my",
        "vn": "vn",
    }
    raw_aqiunits = request.query_params.get("aqiunits")
    if raw_aqiunits and raw_aqiunits.lower() in _VALID_AQI_UNITS:
        aqi_system = _AQI_UNITS_MAP[raw_aqiunits.lower()]
    else:
        aqi_system = unit_system

    wind_unit = unit_config["wind_unit"]
    prep_intensity_unit = unit_config["prep_intensity_unit"]
    prep_accum_unit = unit_config["prep_accum_unit"]
    temp_units = unit_config["temp_units"]
    vis_units = unit_config["vis_units"]
    humid_unit = unit_config["humid_unit"]
    elev_unit = unit_config["elev_unit"]

    weather = WeatherParallel(loc_tag=loc_tag)
    local_tz = tz_name

    base_time = datetime.datetime(
        year=utc_time.year,
        month=utc_time.month,
        day=utc_time.day,
        hour=utc_time.hour,
        minute=utc_time.minute,
        tzinfo=datetime.UTC,
    ).astimezone(local_tz)
    # replace keeps base_time's fold, so the first 01:30 of a fall-back day stays first.
    base_hour = base_time.replace(minute=0, second=0, microsecond=0)
    # Fold 0 is the start of the day in the two awkward cases, where clocks change at
    # midnight: the first midnight where it happens twice (Havana), and where it never
    # happens (Beirut), the reading of 00:00 at the old offset, when clocks jump to 01:00.
    base_day = datetime.datetime(
        year=base_time.year,
        month=base_time.month,
        day=base_time.day,
        tzinfo=local_tz,
    )
    base_day_utc = base_day.astimezone(datetime.UTC)

    if future_day:
        # Adding a day to a local datetime keeps the wall clock, so this is the
        # next local midnight on a 23 or 25 hour day too.
        day_end_utc = (base_day + datetime.timedelta(days=1)).astimezone(datetime.UTC)
        day_end_hours = (
            day_end_utc.replace(tzinfo=None) - now_time
        ).total_seconds() / SECONDS_PER_HOUR
        # Past the GFS/GEFS horizon, a fresh CFS store serves the day up to its
        # last stored hour; excluded, missing or stale, the horizon stays at
        # FUTURE_FORECAST_MAX_HOURS. Time Machine never gets here.
        horizon_hours = FUTURE_FORECAST_MAX_HOURS
        cfs_end = None if ex_cfs else cfs_last_time(cfs_store, now_time)
        if cfs_end is not None:
            now_ts = now_time.replace(tzinfo=datetime.UTC).timestamp()
            horizon_hours = max(
                horizon_hours, int((cfs_end - now_ts) // SECONDS_PER_HOUR)
            )
        if day_end_hours > horizon_hours:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Requested Time is beyond the forecast horizon. The requested "
                    f"local day must end within {horizon_hours} hours "
                    f"(about {round(horizon_hours / 24)} days) of now."
                ),
            )

    base_day_utc_grib = (
        (
            np.datetime64(base_day.astimezone(datetime.UTC).replace(tzinfo=None))
            - np.datetime64(datetime.datetime(1970, 1, 1, 0, 0, 0))
        )
        .astype("timedelta64[s]")
        .astype(np.int32)
    )

    (
        daily_days,
        daily_day_hours,
        output_hours,
        output_days,
        minute_array_grib,
        minute_array,
        inter_tminute,
        inter_pminute,
        inter_phour,
        hour_array_grib,
        hour_array,
        day_array_grib,
    ) = _setup_time_grids(
        # Time Machine and future requests both return one local day (Dark Sky's
        # shape): hourly from local midnight to the next, one daily point.
        time_machine or future_day,
        extend_flag,
        base_time,
        base_day,
        local_tz,
        timemachine_grid_days,
        timemachine_hours,
    )

    if time_machine or future_day:
        output_days = timemachine_days
        # A requested range of days covers their local hours, 23 or 25 on a DST
        # change day; an explicit hours parameter (Time Machine only) stays that
        # many hours.
        if not time_machine or request.query_params.get("hours") is None:
            output_hours = int(
                (day_array_grib[output_days] - day_array_grib[0]) // SECONDS_PER_HOUR
            )

    num_hours = len(hour_array)

    return InitialRequestContext(
        lat=lat,
        lon_in=lon_in,
        lon=lon,
        az_lon=az_lon,
        now_time=now_time,
        utc_time=utc_time,
        time_machine=time_machine,
        future_day=future_day,
        stage=stage,
        loc_tag=loc_tag,
        timing_tracker=timing_tracker,
        tz_offset=tz_offset,
        tz_name=tz_name,
        tz_req=tz_req,
        loc_name=loc_name,
        icon=icon,
        translation=translation,
        extend_flag=extend_flag,
        version=version_val,
        tm_extra=tm_extra,
        exclude_params=exclude_params,
        include_params=include_params,
        extra_vars=extra_vars,
        ex_currently=ex_currently,
        ex_minutely=ex_minutely,
        ex_hourly=ex_hourly,
        ex_daily=ex_daily,
        ex_flags=ex_flags,
        ex_alerts=ex_alerts,
        ex_nbm=ex_nbm,
        ex_hrrr=ex_hrrr,
        ex_gefs=ex_gefs,
        ex_gfs=ex_gfs,
        ex_urma=ex_urma,
        ex_rtma=ex_rtma,
        ex_rtma_ru=ex_rtma_ru,
        ex_ecmwf=ex_ecmwf,
        ex_dwd_mosmix=ex_dwd_mosmix,
        ex_aigefs=ex_aigefs,
        ex_aigfs=ex_aigfs,
        ex_aifs=ex_aifs,
        ex_raqdps=ex_raqdps,
        ex_silam=ex_silam,
        ex_rdaqa=ex_rdaqa,
        ex_hrdps=ex_hrdps,
        ex_gdps=ex_gdps,
        ex_geps=ex_geps,
        ex_reps=ex_reps,
        ex_cfs=ex_cfs,
        ex_librewxr=ex_librewxr,
        inc_day_night=inc_day_night,
        inc_aimodels=inc_aimodels,
        inc_rrfs=inc_rrfs,
        inc_airqualitydetails=inc_airqualitydetails,
        summary_text=summary_text,
        unit_system=unit_system,
        aqi_system=aqi_system,
        wind_unit=wind_unit,
        prep_intensity_unit=prep_intensity_unit,
        prep_accum_unit=prep_accum_unit,
        temp_units=temp_units,
        vis_units=vis_units,
        humid_unit=humid_unit,
        elev_unit=elev_unit,
        read_wmo_alerts=read_wmo_alerts,
        weather=weather,
        local_tz=local_tz,
        base_time=base_time,
        base_hour=base_hour,
        base_day=base_day,
        base_day_utc=base_day_utc,
        base_day_utc_grib=base_day_utc_grib,
        daily_days=daily_days,
        daily_day_hours=daily_day_hours,
        output_hours=output_hours,
        output_days=output_days,
        minute_array_grib=minute_array_grib,
        minute_array=minute_array,
        inter_tminute=inter_tminute,
        inter_pminute=inter_pminute,
        inter_phour=inter_phour,
        hour_array_grib=hour_array_grib,
        hour_array=hour_array,
        day_array_grib=day_array_grib,
        num_hours=num_hours,
    )
