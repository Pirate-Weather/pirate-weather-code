"""Currently block helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from API.api_utils import (
    calculate_apparent_temperature,
    clipLog,
    estimate_cfs_gust,
    estimate_cfs_uv_index,
    estimate_cfs_visibility,
    estimate_visibility_gultepe_rh_pr_numpy,
    relative_humidity_from_dewpoint_c,
)
from API.constants.aqi_const import (
    AQ_LEAD_IN_HOURS,
    RDAQA_CURRENT_MAX_AGE_HOURS,
    compute_aqi_array,
    compute_aqi_with_lead_in,
)
from API.constants.clip_const import (
    CLIP_AQI,
    CLIP_CAPE,
    CLIP_CIN,
    CLIP_CLOUD,
    CLIP_CO_PPB,
    CLIP_HUMIDITY,
    CLIP_IL_AQI,
    CLIP_K_INDEX,
    CLIP_LIFTED_INDEX,
    CLIP_NO2_PPB,
    CLIP_O3_PPB,
    CLIP_OZONE,
    CLIP_PM10,
    CLIP_PM25,
    CLIP_PRESSURE,
    CLIP_SMOKE,
    CLIP_SO2_PPB,
    CLIP_SOLAR,
    CLIP_TEMP,
    CLIP_UV,
    CLIP_VERTICAL_VELOCITY,
    CLIP_VIS,
    CLIP_WIND,
)
from API.constants.forecast_const import (
    DATA_CURRENT,
    DATA_DAY,
    DATA_HOURLY,
    DATA_MINUTELY,
)
from API.constants.model_const import (
    CFS,
    DWD_MOSMIX,
    ECMWF,
    ERA5,
    GDPS,
    GFS,
    HRDPS,
    HRRR,
    HRRR_SUBH,
    LIBREWXR,
    NBM,
    RRFS,
    RRFS_SUBH,
    RTMA_RU,
    URMA,
)
from API.constants.shared_const import (
    LIGHTNING_MAX_AGE_SECONDS,
    LIGHTNING_SEARCH_DISTANCE_M,
    LIGHTNING_THUNDERSTORM_DISTANCE_M,
    MISSING_DATA,
)
from API.legacy.current import get_legacy_current_summary
from API.PirateText import calculate_text
from API.PirateTextHelper import estimate_snow_height
from API.utils.fire import calculate_fosberg_fire_index
from API.utils.geo import is_in_canada
from API.utils.source_priority import should_gfs_precede_dwd


@dataclass
class CurrentSection:
    """Container for currently results."""

    currently: dict
    interp_current: np.ndarray
    # The hourly rows with a share in the interpolated values: one at the full hour
    hour_rows: list[int]


@dataclass
class InterpolationState:
    """Container for interpolation state."""

    idx1: int
    idx2: int
    fac1: float
    fac2: float


def _select_value(strategies, default=MISSING_DATA, used=None):
    """
    Select the first valid (non-NaN) value from a list of strategies.

    Args:
        strategies: List of (predicate, getter, source) tuples; source is the
            name added to ``used`` when that strategy supplies the value, or
            None for a value derived from fields already selected.
        default: Default value if no strategy matches or all return NaN.
        used: Set collecting the sources that supplied a value (flags.sources),
            or None.

    Returns:
        Selected value or default.
    """
    for predicate, getter, source in strategies:
        if predicate():
            val = getter()
            # Check if value is valid (not NaN) before returning
            if val is not None and not np.isnan(val):
                if used is not None and source is not None:
                    used.add(source)
                return val
    return default


def _urma_with_gfs_fallback(
    urma: np.ndarray | None, gfs: np.ndarray | None
) -> np.ndarray | None:
    """Fill missing URMA observations per hour for current-time interpolation."""
    if urma is None or gfs is None:
        return urma
    combined = urma.copy()
    fields = {
        "temp": "temp",
        "dew": "dew",
        "gust": "gust",
        "vis": "vis",
        "cloud": "cloud",
        "pressure": "station_pressure",
    }
    for urma_field, gfs_field in fields.items():
        col = URMA[urma_field]
        missing = ~np.isfinite(combined[:, col])
        combined[missing, col] = gfs[missing, GFS[gfs_field]]
    missing_wind = ~np.isfinite(combined[:, URMA["wind_u"]]) | ~np.isfinite(
        combined[:, URMA["wind_v"]]
    )
    for field in ("wind_u", "wind_v"):
        combined[missing_wind, URMA[field]] = gfs[missing_wind, GFS[field]]
    missing_humidity = ~np.isfinite(combined[:, URMA["humidity"]])
    combined[missing_humidity, URMA["humidity"]] = (
        gfs[missing_humidity, GFS["humidity"]] * 0.01
    )
    return combined


# Pre-define priority orders for currently block.
# Metrics without ECMWF entries reuse the same order and simply skip sources
# that are not present in their source_map.
_CURRENTLY_ORDER_CANADA = [
    "rtma_ru",
    "hrrrsubh",
    "hrdps",
    "reps",
    "gdps",
    "geps",
    "nbm",
    "hrrr",
    "ecmwf_ifs",
    "era5",
    "gfs",
    "gefs",
    "dwd_mosmix",
    "cfs",
]
_CURRENTLY_ORDER_NA = [
    "rtma_ru",
    "hrrrsubh",
    "nbm",
    "hrrr",
    "ecmwf_ifs",
    "era5",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "dwd_mosmix",
    "hrdps",
    "reps",
    "cfs",
]
_CURRENTLY_ORDER_ROW = [
    "rtma_ru",
    "hrrrsubh",
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "ecmwf_ifs",
    "era5",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "hrdps",
    "reps",
    "cfs",
]
_CURRENTLY_ORDER_AI_NA = [
    "gefs",
    "gfs",
    "ecmwf_ifs",
    "rtma_ru",
    "hrrrsubh",
    "nbm",
    "hrrr",
    "gdps",
    "geps",
    "dwd_mosmix",
    "era5",
    "hrdps",
    "reps",
    "cfs",
]
_CURRENTLY_ORDER_AI_ROW = [
    "ecmwf_ifs",
    "rtma_ru",
    "hrrrsubh",
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "era5",
    "hrdps",
    "reps",
    "cfs",
]


def _build_source_strategies(
    source_map,
    lat,
    lon,
    *,
    has_ecmwf=None,
    prioritize_ai_models=False,
):
    """
    Build source strategies in priority order based on location.

    Args:
        source_map: Dictionary mapping source names to (predicate, getter) tuples.
        lat: Latitude.
        lon: Longitude.
        has_ecmwf: Backward-compatible no-op flag retained for existing callers.
        prioritize_ai_models: Whether to prioritize AI model sources in the stacking order.

    Returns:
        List of (predicate, getter, source) tuples in priority order.
    """
    if is_in_canada(lat, lon) and not prioritize_ai_models:
        order = _CURRENTLY_ORDER_CANADA
    else:
        gfs_before_dwd = should_gfs_precede_dwd(lat, lon)

        # Select pre-defined priority order
        if prioritize_ai_models and gfs_before_dwd:
            order = _CURRENTLY_ORDER_AI_NA
        elif prioritize_ai_models and not gfs_before_dwd:
            order = _CURRENTLY_ORDER_AI_ROW
        elif gfs_before_dwd:
            # North America
            order = _CURRENTLY_ORDER_NA
        else:
            # Rest of world
            order = _CURRENTLY_ORDER_ROW

    if "urma" in source_map:
        order = ("urma", *order)
    # RRFS is only read for include=rrfs, which asks for it ahead of every other
    # source; its sub-hourly fields come before its hourly ones, as for HRRR.
    order = ("rrfssubh", "rrfs", *order)

    # Build strategies in priority order
    strategies = []
    for source in order:
        if source in source_map:
            strategies.append((*source_map[source], source))

    return strategies


def _interp_scalar(merged, key, state: InterpolationState):
    """
    Interpolate scalar value between two time points.

    Args:
        merged: Merged data array.
        key: Key for the value in the array.
        state: Interpolation state.

    Returns:
        Interpolated value.
    """
    return merged[state.idx1, key] * state.fac1 + merged[state.idx2, key] * state.fac2


def _interp_direction(merged, key, state: InterpolationState):
    """
    Interpolate a direction in degrees the short way round the circle.

    A linear blend of 350 and 10 degrees passes through south instead of north.

    Args:
        merged: Merged data array.
        key: Key for the direction in the array.
        state: Interpolation state; fac1 and fac2 sum to 1.

    Returns:
        Interpolated direction in degrees.
    """
    start = merged[state.idx1, key]
    shortest_arc = (merged[state.idx2, key] - start + 180.0) % 360.0 - 180.0
    return (start + state.fac2 * shortest_arc) % 360.0


def _interp_uv_magnitude(merged, u_key, v_key, state: InterpolationState):
    """
    Interpolate UV vector magnitude between two time points.

    Args:
        merged: Merged data array.
        u_key: Key for U component.
        v_key: Key for V component.
        state: Interpolation state.

    Returns:
        Interpolated magnitude.
    """
    return math.sqrt(
        (
            merged[state.idx1, u_key] * state.fac1
            + merged[state.idx2, u_key] * state.fac2
        )
        ** 2
        + (
            merged[state.idx1, v_key] * state.fac1
            + merged[state.idx2, v_key] * state.fac2
        )
        ** 2
    )


def _bearing_from_components(u_val, v_val):
    """
    Calculate wind bearing from U and V components.

    Args:
        u_val: U component of wind.
        v_val: V component of wind.

    Returns:
        Wind bearing in degrees.
    """
    return np.rad2deg(np.mod(np.arctan2(u_val, v_val) + np.pi, 2 * np.pi))


def _calculate_era5_relative_humidity(
    ERA5_MERGED, state: InterpolationState, humidUnit
):
    """
    Calculate relative humidity from ERA5 data.

    Args:
        ERA5_MERGED: ERA5 merged data.
        state: Interpolation state.
        humidUnit: Humidity unit.

    Returns:
        Interpolated relative humidity.
    """
    hours = [state.idx1, state.idx2]
    humid_fac1, humid_fac2 = relative_humidity_from_dewpoint_c(
        ERA5_MERGED[hours, ERA5["2m_temperature"]],
        ERA5_MERGED[hours, ERA5["2m_dewpoint_temperature"]],
    )

    return (humid_fac1 * state.fac1 + humid_fac2 * state.fac2) * 100 * humidUnit


def _get_temp(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current temperature from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.

    Returns:
        Current temperature.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_scalar(model_data["URMA_Merged"], URMA["temp"], state),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: model_data["dataOut_rtma_ru"][0, RTMA_RU["temp"]],
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["temp"]],
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["temp"]],
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["temp"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["temp"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["temp"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["temp"], state
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: _interp_scalar(model_data["ECMWF_Merged"], ECMWF["temp"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["temp"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"], ERA5["2m_temperature"], state
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _interp_scalar(model_data["CFS_Merged"], CFS["temp"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_TEMP["min"], CLIP_TEMP["max"], "Temperature Current")


def _get_dew(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current dew point from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current dew point.
    """
    # Use same source priority logic as temperature (DWD-aware)
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_scalar(model_data["URMA_Merged"], URMA["dew"], state),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: model_data["dataOut_rtma_ru"][0, RTMA_RU["dew"]],
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["dew"]],
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["dew"]],
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["dew"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["dew"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["dew"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["dew"], state
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: _interp_scalar(model_data["ECMWF_Merged"], ECMWF["dew"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["dew"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"], ERA5["2m_dewpoint_temperature"], state
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _interp_scalar(model_data["CFS_Merged"], CFS["dew"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_TEMP["min"], CLIP_TEMP["max"], "Dewpoint Current")


def _get_humidity(
    sourceList,
    model_data,
    state: InterpolationState,
    humidUnit,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current humidity from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        humidUnit: Humidity unit.

    Returns:
        Current humidity.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_scalar(model_data["URMA_Merged"], URMA["humidity"], state),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: model_data["dataOut_rtma_ru"][0, RTMA_RU["humidity"]],
        ),
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: (
                _interp_scalar(model_data["RRFS_Merged"], RRFS["humidity"], state)
                * humidUnit
            ),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: (
                _interp_scalar(model_data["HRRR_Merged"], HRRR["humidity"], state)
                * humidUnit
            ),
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: (
                _interp_scalar(model_data["HRDPS_Merged"], HRDPS["rh"], state)
                * humidUnit
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: (
                _interp_scalar(model_data["GDPS_Merged"], GDPS["rh"], state) * humidUnit
            ),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: (
                _interp_scalar(model_data["NBM_Merged"], NBM["humidity"], state)
                * humidUnit
            ),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: (
                _interp_scalar(
                    model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["humidity"], state
                )
                * humidUnit
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: (
                _interp_scalar(model_data["GFS_Merged"], GFS["humidity"], state)
                * humidUnit
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: (
                _interp_scalar(model_data["ECMWF_Merged"], ECMWF["humidity"], state)
                * humidUnit
            ),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _calculate_era5_relative_humidity(
                model_data["ERA5_MERGED"], state, humidUnit
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: (
                _interp_scalar(model_data["CFS_Merged"], CFS["humidity"], state)
                * humidUnit
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_HUMIDITY["min"], CLIP_HUMIDITY["max"], "Humidity Current")


def _get_pressure(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current pressure from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current pressure.
    """
    source_map = {
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(model_data["RRFS_Merged"], RRFS["pressure"], state),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: _interp_scalar(model_data["HRRR_Merged"], HRRR["pressure"], state),
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(
                model_data["HRDPS_Merged"], HRDPS["pressure"], state
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["pressure"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["pressure"], state
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: _interp_scalar(
                model_data["ECMWF_Merged"], ECMWF["pressure"], state
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["pressure"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"], ERA5["mean_sea_level_pressure"], state
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _interp_scalar(model_data["CFS_Merged"], CFS["pressure"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_PRESSURE["min"], CLIP_PRESSURE["max"], "Pressure Current")


def _get_wind(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current wind speed from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current wind speed.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_uv_magnitude(
                model_data["URMA_Merged"], URMA["wind_u"], URMA["wind_v"], state
            ),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: math.sqrt(
                model_data["dataOut_rtma_ru"][0, RTMA_RU["wind_u"]] ** 2
                + model_data["dataOut_rtma_ru"][0, RTMA_RU["wind_v"]] ** 2
            ),
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: math.sqrt(
                model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["wind_u"]] ** 2
                + model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["wind_v"]] ** 2
            ),
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: math.sqrt(
                model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["wind_u"]] ** 2
                + model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["wind_v"]] ** 2
            ),
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["wind"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["wind"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["wind"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_uv_magnitude(
                model_data["DWD_MOSMIX_Merged"],
                DWD_MOSMIX["wind_u"],
                DWD_MOSMIX["wind_v"],
                state,
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: _interp_uv_magnitude(
                model_data["ECMWF_Merged"],
                ECMWF["wind_u"],
                ECMWF["wind_v"],
                state,
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_uv_magnitude(
                model_data["GFS_Merged"], GFS["wind_u"], GFS["wind_v"], state
            ),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_uv_magnitude(
                model_data["ERA5_MERGED"],
                ERA5["10m_u_component_of_wind"],
                ERA5["10m_v_component_of_wind"],
                state,
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _interp_uv_magnitude(
                model_data["CFS_Merged"], CFS["wind_u"], CFS["wind_v"], state
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_WIND["min"], CLIP_WIND["max"], "WindSpeed Current")


def _get_gust(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current wind gust from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current wind gust.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_scalar(model_data["URMA_Merged"], URMA["gust"], state),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: model_data["dataOut_rtma_ru"][0, RTMA_RU["gust"]],
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["gust"]],
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["gust"]],
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["gust"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["gust"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["gust"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["gust"], state
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["gust"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"],
                ERA5["instantaneous_10m_wind_gust"],
                state,
            ),
        ),
        # The same estimate as CFS's hourly gust, from the current wind
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: estimate_cfs_gust(
                _interp_uv_magnitude(
                    model_data["CFS_Merged"], CFS["wind_u"], CFS["wind_v"], state
                )
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return clipLog(val, CLIP_WIND["min"], CLIP_WIND["max"], "Gust Current")


def _get_intensity(
    sourceList,
    model_data,
    state: InterpolationState,
    InterPminute,
    InterPcurrent,
):
    """
    Calculates the intensity (e.g., precipitation rate) based on available data sources.

    Args:
        sourceList (list): A list of strings indicating the data sources to consider (e.g., "era5").
        model_data (dict): A dictionary containing various model data arrays.
        state (InterpolationState): An object holding interpolation state information.
        InterPminute: Placeholder for minute-level interpolation data or parameters.
        InterPcurrent: Placeholder for current-level interpolation data or parameters.

    Returns:
        float: The calculated intensity values:
        - intensity: The total intensity (e.g., precipitation rate).
        - rain_intensity: The rain intensity (e.g., precipitation rate).
        - snow_intensity: The snow intensity (e.g., precipitation rate).
        - ice_intensity: The ice intensity (e.g., precipitation rate).
        - prob: The probability of precipitation
        - error: The error in the intensity calculation.
    """

    if "era5" in sourceList:
        era5 = model_data["ERA5_MERGED"]
        intensity = (
            (
                era5[state.idx1, ERA5["large_scale_rain_rate"]]
                + era5[state.idx1, ERA5["convective_rain_rate"]]
                + era5[state.idx1, ERA5["large_scale_snowfall_rate_water_equivalent"]]
                + era5[state.idx1, ERA5["convective_snowfall_rate_water_equivalent"]]
            )
            * state.fac1
            + (
                era5[state.idx2, ERA5["large_scale_rain_rate"]]
                + era5[state.idx2, ERA5["convective_rain_rate"]]
                + era5[state.idx2, ERA5["large_scale_snowfall_rate_water_equivalent"]]
                + era5[state.idx2, ERA5["convective_snowfall_rate_water_equivalent"]]
            )
            * state.fac2
        ) * 3600

        rain_intensity = (
            (
                era5[state.idx1, ERA5["large_scale_rain_rate"]]
                + era5[state.idx1, ERA5["convective_rain_rate"]]
            )
            * state.fac1
            + (
                era5[state.idx2, ERA5["large_scale_rain_rate"]]
                + era5[state.idx2, ERA5["convective_rain_rate"]]
            )
            * state.fac2
        ) * 3600

        era5_current_snow_we = (
            (
                era5[state.idx1, ERA5["large_scale_snowfall_rate_water_equivalent"]]
                + era5[state.idx1, ERA5["convective_snowfall_rate_water_equivalent"]]
            )
            * state.fac1
            + (
                era5[state.idx2, ERA5["large_scale_snowfall_rate_water_equivalent"]]
                + era5[state.idx2, ERA5["convective_snowfall_rate_water_equivalent"]]
            )
            * state.fac2
        ) * 3600

        # A time-machine hour ERA5 doesn't have yet (NaN) falls through to the
        # other sources (GFS history) below.
        if np.isfinite(intensity):
            used = model_data.get("used_sources")
            if used is not None:
                used.add("era5")
            snow_intensity = estimate_snow_height(
                np.array([era5_current_snow_we]),
                np.array([InterPcurrent[DATA_CURRENT["temp"]]]),
                np.array([InterPcurrent[DATA_CURRENT["wind"]]]),
            )[0]
            return (
                intensity,
                rain_intensity,
                snow_intensity,
                0,
                MISSING_DATA,
                MISSING_DATA,
            )
    return (
        InterPminute[0, DATA_MINUTELY["intensity"]],
        InterPminute[0, DATA_MINUTELY["rain_intensity"]],
        InterPminute[0, DATA_MINUTELY["snow_intensity"]],
        InterPminute[0, DATA_MINUTELY["ice_intensity"]],
        InterPminute[0, DATA_MINUTELY["prob"]],
        InterPminute[0, DATA_MINUTELY["error"]],
    )


def _get_bearing(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current wind bearing from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current wind bearing.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _bearing_from_components(
                model_data["URMA_Merged"][state.idx2, URMA["wind_u"]],
                model_data["URMA_Merged"][state.idx2, URMA["wind_v"]],
            ),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: _bearing_from_components(
                model_data["dataOut_rtma_ru"][0, RTMA_RU["wind_u"]],
                model_data["dataOut_rtma_ru"][0, RTMA_RU["wind_v"]],
            ),
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: _bearing_from_components(
                model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["wind_u"]],
                model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["wind_v"]],
            ),
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: _bearing_from_components(
                model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["wind_u"]],
                model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["wind_v"]],
            ),
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_direction(
                model_data["HRDPS_Merged"], HRDPS["wind_dir"], state
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_direction(
                model_data["GDPS_Merged"], GDPS["wind_dir"], state
            ),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: model_data["NBM_Merged"][state.idx2, NBM["bearing"]],
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _bearing_from_components(
                model_data["DWD_MOSMIX_Merged"][state.idx2, DWD_MOSMIX["wind_u"]],
                model_data["DWD_MOSMIX_Merged"][state.idx2, DWD_MOSMIX["wind_v"]],
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: _bearing_from_components(
                model_data["ECMWF_Merged"][state.idx2, ECMWF["wind_u"]],
                model_data["ECMWF_Merged"][state.idx2, ECMWF["wind_v"]],
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _bearing_from_components(
                model_data["GFS_Merged"][state.idx2, GFS["wind_u"]],
                model_data["GFS_Merged"][state.idx2, GFS["wind_v"]],
            ),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _bearing_from_components(
                model_data["ERA5_MERGED"][state.idx2, ERA5["10m_u_component_of_wind"]],
                model_data["ERA5_MERGED"][state.idx2, ERA5["10m_v_component_of_wind"]],
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _bearing_from_components(
                model_data["CFS_Merged"][state.idx2, CFS["wind_u"]],
                model_data["CFS_Merged"][state.idx2, CFS["wind_v"]],
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    return _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )


def _get_cloud(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current cloud cover from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current cloud cover.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: (
                _interp_scalar(model_data["URMA_Merged"], URMA["cloud"], state) * 0.01
            ),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: model_data["dataOut_rtma_ru"][0, RTMA_RU["cloud"]] * 0.01,
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: (
                _interp_scalar(model_data["HRDPS_Merged"], HRDPS["cloud"], state) * 0.01
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: (
                _interp_scalar(model_data["GDPS_Merged"], GDPS["cloud"], state) * 0.01
            ),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: (
                _interp_scalar(model_data["NBM_Merged"], NBM["cloud"], state) * 0.01
            ),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: (
                _interp_scalar(
                    model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["cloud"], state
                )
                * 0.01
            ),
        ),
        "ecmwf_ifs": (
            lambda: "ecmwf_ifs" in sourceList,
            lambda: (
                _interp_scalar(model_data["ECMWF_Merged"], ECMWF["cloud"], state) * 0.01
            ),
        ),
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: (
                _interp_scalar(model_data["RRFS_Merged"], RRFS["cloud"], state) * 0.01
            ),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: (
                _interp_scalar(model_data["HRRR_Merged"], HRRR["cloud"], state) * 0.01
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: (
                _interp_scalar(model_data["GFS_Merged"], GFS["cloud"], state) * 0.01
            ),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"],
                ERA5["total_cloud_cover"],
                state,
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: (
                _interp_scalar(model_data["CFS_Merged"], CFS["cloud"], state) * 0.01
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=True,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return clipLog(val, CLIP_CLOUD["min"], CLIP_CLOUD["max"], "Cloud Current")


def _get_uv(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current UV index from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current UV index.
    """
    source_map = {
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["uv"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["uv"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: (
                _interp_scalar(model_data["GFS_Merged"], GFS["uv"], state)
                * 18.9
                * 0.025
            ),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: (
                _interp_scalar(
                    model_data["ERA5_MERGED"],
                    ERA5["downward_uv_radiation_at_the_surface"],
                    state,
                )
                / 3600
                * 40
                * 0.0025
            ),
        ),
        # The same estimate as CFS's hourly UV, at the current time (its
        # interpolated time column) and cloud cover
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: estimate_cfs_uv_index(
                lat,
                lon,
                _interp_scalar(model_data["CFS_Merged"], 0, state),
                _interp_scalar(model_data["CFS_Merged"], CFS["cloud"], state) * 0.01,
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return clipLog(val, CLIP_UV["min"], CLIP_UV["max"], "UV Current")


def _get_station_pressure(sourceList, model_data, state: InterpolationState, used=None):
    """
    Get current station pressure from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        used: Set to add the supplying source to (flags.sources), or None; only
            given when stationPressure is returned.

    Returns:
        Current station pressure.
    """
    val = MISSING_DATA
    source = None
    if "rtma_ru" in sourceList and "urma" not in sourceList:
        val = model_data["dataOut_rtma_ru"][0, RTMA_RU["pressure"]]
        source = "rtma_ru"
    else:
        # URMA, then ERA5 ahead of GFS, each filling what the one before lacks
        # (in time machine, an hour ERA5 doesn't have yet falls to GFS history).
        if "urma" in sourceList:
            val = _interp_scalar(model_data["URMA_Merged"], URMA["pressure"], state)
            source = "urma"
        if not np.isfinite(val) and "era5" in sourceList:
            val = _interp_scalar(
                model_data["ERA5_MERGED"], ERA5["surface_pressure"], state
            )
            source = "era5"
        if not np.isfinite(val) and "gfs" in sourceList:
            val = _interp_scalar(
                model_data["GFS_Merged"], GFS["station_pressure"], state
            )
            source = "gfs"
        if not np.isfinite(val) and model_data.get("CFS_Merged") is not None:
            val = _interp_scalar(
                model_data["CFS_Merged"], CFS["station_pressure"], state
            )
            source = "cfs"
    if used is not None and source is not None and np.isfinite(val):
        used.add(source)

    return clipLog(
        val,
        CLIP_PRESSURE["min"],
        CLIP_PRESSURE["max"],
        "Station Pressure Current",
    )


def _get_vis(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current visibility from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current visibility.
    """
    source_map = {
        "urma": (
            lambda: "urma" in sourceList,
            lambda: _interp_scalar(model_data["URMA_Merged"], URMA["vis"], state),
        ),
        "rtma_ru": (
            lambda: "rtma_ru" in sourceList,
            lambda: (
                16090
                if model_data["dataOut_rtma_ru"][0, RTMA_RU["vis"]] >= 15999
                else model_data["dataOut_rtma_ru"][0, RTMA_RU["vis"]]
            ),
        ),
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["vis"]],
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["vis"]],
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["vis"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["vis"], state
            ),
        ),
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(model_data["RRFS_Merged"], RRFS["vis"], state),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: _interp_scalar(model_data["HRRR_Merged"], HRRR["vis"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["vis"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: estimate_visibility_gultepe_rh_pr_numpy(
                model_data["ERA5_MERGED"][state.idx1, :] * state.fac1
                + model_data["ERA5_MERGED"][state.idx2, :] * state.fac2,
                var_index=ERA5,
                var_axis=1,
            ),
        ),
        # The same estimate as CFS's hourly visibility, from the current hour's
        # interpolated temperature, humidity (%), precipitation and wind
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: estimate_cfs_visibility(
                _interp_scalar(model_data["CFS_Merged"], CFS["temp"], state),
                _interp_scalar(model_data["CFS_Merged"], CFS["humidity"], state),
                _interp_scalar(model_data["CFS_Merged"], CFS["intensity"], state),
                _interp_uv_magnitude(
                    model_data["CFS_Merged"], CFS["wind_u"], CFS["wind_v"], state
                ),
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return np.clip(val, CLIP_VIS["min"], CLIP_VIS["max"])


def _get_ozone(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current ozone from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current ozone.
    """
    source_map = {
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["ozone"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["ozone"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: (
                _interp_scalar(
                    model_data["ERA5_MERGED"],
                    ERA5["total_column_ozone"],
                    state,
                )
                * 46696
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return clipLog(val, CLIP_OZONE["min"], CLIP_OZONE["max"], "Ozone Current")


def _get_lightning(librewxr_data, lightning_time, current_time):
    """Nearest recent satellite lightning strike at the point, from LibreWXR's T+0 row.

    Returns ``(distance_m, bearing_deg, count)`` or None when the point has no lightning
    data: outside satellite coverage (NaN distance), or fields computed
    (``lightning_time``, the store's attribute) more than LIGHTNING_MAX_AGE_SECONDS
    from the current time, since they have no forecast steps to fall back on. A
    distance of +inf means no recent strike within LIGHTNING_SEARCH_DISTANCE_M;
    ``count`` is the number of recent strikes within LIGHTNING_COUNT_DISTANCE_M.
    """
    # A store published before the lightning export has only the radar column
    # and no lightning_time
    if librewxr_data is None or lightning_time is None:
        return None
    if librewxr_data.shape[1] <= LIBREWXR["lightning_count"]:
        return None
    if abs(current_time - lightning_time) > LIGHTNING_MAX_AGE_SECONDS:
        return None
    distance = librewxr_data[0, LIBREWXR["lightning_dist"]]
    if np.isnan(distance):
        return None
    return (
        float(distance),
        float(librewxr_data[0, LIBREWXR["lightning_dir"]]),
        float(librewxr_data[0, LIBREWXR["lightning_count"]]),
    )


def _get_storm(sourceList, model_data, state: InterpolationState, lightning=None):
    """
    Get current storm distance and bearing from available sources.

    Satellite lightning (``lightning``, from ``_get_lightning``) takes precedence
    wherever it is available: it is an observation of thunderstorms, where the
    GFS distance is to the nearest forecast precipitation above a threshold. With
    no strike within LIGHTNING_SEARCH_DISTANCE_M, lightning still rules a nearer
    storm out, so the GFS distance is floored there (its bearing kept).

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lightning: ``_get_lightning``'s ``(distance_m, bearing_deg, count)``, or None.

    Returns:
        Tuple of (storm distance, storm bearing).
    """
    used = model_data.get("used_sources")
    if lightning is not None and np.isfinite(lightning[0]):
        if used is not None:
            used.add("librewxr")
        return lightning[0], lightning[1]

    if "gfs" in sourceList:
        dist = np.maximum(
            (
                model_data["GFS_Merged"][state.idx1, GFS["storm_dist"]] * state.fac1
                + model_data["GFS_Merged"][state.idx2, GFS["storm_dist"]] * state.fac2
            ),
            0,
        )
        bearing = model_data["GFS_Merged"][state.idx2, GFS["storm_dir"]]
        if used is not None and np.isfinite(dist):
            used.add("gfs")
    else:
        dist, bearing = MISSING_DATA, MISSING_DATA

    if lightning is not None:
        # No strike within the search distance
        if used is not None:
            used.add("librewxr")
        if not dist >= LIGHTNING_SEARCH_DISTANCE_M:
            dist = LIGHTNING_SEARCH_DISTANCE_M
    return dist, bearing


def _get_smoke(sourceList, model_data, state: InterpolationState):
    """
    Get current smoke from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current smoke.
    """
    used = model_data.get("used_sources")
    if model_data.get("RRFS_Merged") is not None:
        val = (
            model_data["RRFS_Merged"][state.idx1, RRFS["smoke"]] * state.fac1
            + model_data["RRFS_Merged"][state.idx2, RRFS["smoke"]] * state.fac2
        )
        if not np.isnan(val):
            if used is not None:
                used.add("rrfs")
            return clipLog(val, CLIP_SMOKE["min"], CLIP_SMOKE["max"], "Smoke Current")
    if model_data["has_hrrr_merged"]:
        val = (
            model_data["HRRR_Merged"][state.idx1, HRRR["smoke"]] * state.fac1
            + model_data["HRRR_Merged"][state.idx2, HRRR["smoke"]] * state.fac2
        )
        if used is not None and not np.isnan(val):
            used.add("hrrr")
        return clipLog(val, CLIP_SMOKE["min"], CLIP_SMOKE["max"], "Smoke Current")
    else:
        return MISSING_DATA


def _get_solar(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current solar radiation from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current solar radiation.
    """
    source_map = {
        "rrfssubh": (
            lambda: model_data.get("rrfsSubHInterpolation") is not None,
            lambda: model_data["rrfsSubHInterpolation"][0, RRFS_SUBH["solar"]],
        ),
        "hrrrsubh": (
            lambda: "hrrrsubh" in sourceList,
            lambda: model_data["hrrrSubHInterpolation"][0, HRRR_SUBH["solar"]],
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["solar"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["solar"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["solar"], state),
        ),
        "dwd_mosmix": (
            lambda: "dwd_mosmix" in sourceList,
            lambda: _interp_scalar(
                model_data["DWD_MOSMIX_Merged"], DWD_MOSMIX["solar"], state
            ),
        ),
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(model_data["RRFS_Merged"], RRFS["solar"], state),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: _interp_scalar(model_data["HRRR_Merged"], HRRR["solar"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["solar"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: (
                _interp_scalar(
                    model_data["ERA5_MERGED"],
                    ERA5["surface_solar_radiation_downwards"],
                    state,
                )
                / 3600
            ),
        ),
        "cfs": (
            lambda: model_data.get("CFS_Merged") is not None,
            lambda: _interp_scalar(model_data["CFS_Merged"], CFS["solar"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(
        strategies, default=MISSING_DATA, used=model_data.get("used_sources")
    )
    return clipLog(val, CLIP_SOLAR["min"], CLIP_SOLAR["max"], "Solar Current")


def _get_cape(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current CAPE from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.

    Returns:
        Current CAPE.
    """
    source_map = {
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(model_data["HRDPS_Merged"], HRDPS["cape"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["cape"], state),
        ),
        "nbm": (
            lambda: "nbm" in sourceList,
            lambda: _interp_scalar(model_data["NBM_Merged"], NBM["cape"], state),
        ),
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(model_data["RRFS_Merged"], RRFS["cape"], state),
        ),
        "hrrr": (
            lambda: model_data["has_hrrr_merged"],
            lambda: _interp_scalar(model_data["HRRR_Merged"], HRRR["cape"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["cape"], state),
        ),
        "era5": (
            lambda: "era5" in sourceList,
            lambda: _interp_scalar(
                model_data["ERA5_MERGED"],
                ERA5["convective_available_potential_energy"],
                state,
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_CAPE["min"], CLIP_CAPE["max"], "CAPE Current")


def _get_feels_like(
    sourceList, model_data, state: InterpolationState, timeMachine, apparent
):
    """
    Get current feels-like temperature from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        timeMachine: Whether this is a time machine request.
        apparent: Apparent temperature.

    Returns:
        Current feels-like temperature.
    """
    val = _select_value(
        [
            (
                lambda: timeMachine and model_data.get("urma_active_current", False),
                lambda: apparent,
                None,
            ),
            (
                lambda: "nbm" in sourceList,
                lambda: _interp_scalar(
                    model_data["NBM_Merged"], NBM["apparent"], state
                ),
                "nbm",
            ),
            # Time machine with ERA5 for this hour: computed from ERA5's
            # temperature, wind and humidity, ahead of GFS's apparent temperature.
            (
                lambda: (
                    timeMachine
                    and "era5" in sourceList
                    and np.isfinite(
                        _interp_scalar(
                            model_data["ERA5_MERGED"], ERA5["2m_temperature"], state
                        )
                    )
                ),
                lambda: apparent,
                None,
            ),
            (
                lambda: "gfs" in sourceList,
                lambda: _interp_scalar(
                    model_data["GFS_Merged"], GFS["apparent"], state
                ),
                "gfs",
            ),
            # CFS has no apparent temperature: computed from the current
            # temperature, humidity, wind and solar, which are CFS's on its hours
            # (and record their own sources).
            (
                lambda: model_data.get("CFS_Merged") is not None,
                lambda: apparent,
                None,
            ),
            (lambda: timeMachine, lambda: apparent, None),
        ],
        default=MISSING_DATA,
        used=model_data.get("used_sources"),
    )
    return clipLog(
        val, CLIP_TEMP["min"], CLIP_TEMP["max"], "Apparent Temperature Current"
    )


def _get_fire(temp_c, humidity_fraction, wind_speed_ms):
    """
    Get current fire index from derived current weather fields.

    Args:
        temp_c: Current temperature in Celsius.
        humidity_fraction: Current relative humidity fraction [0, 1].
        wind_speed_ms: Current wind speed in m/s.

    Returns:
        Current fire index.
    """
    if (
        not np.isfinite(temp_c)
        or not np.isfinite(humidity_fraction)
        or not np.isfinite(wind_speed_ms)
    ):
        return MISSING_DATA
    fire_index = calculate_fosberg_fire_index(
        np.array([temp_c]),
        np.array([humidity_fraction]),
        np.array([wind_speed_ms]),
    )[0]
    if np.isnan(fire_index):
        return MISSING_DATA
    return float(fire_index)


def _get_lifted_index(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current lifted index from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current lifted index.
    """
    source_map = {
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(
                model_data["RRFS_Merged"], RRFS["lifted_index"], state
            ),
        ),
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(
                model_data["HRDPS_Merged"], HRDPS["lifted_index"], state
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(
                model_data["GDPS_Merged"], GDPS["lifted_index"], state
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(
                model_data["GFS_Merged"], GFS["lifted_index"], state
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(
        val, CLIP_LIFTED_INDEX["min"], CLIP_LIFTED_INDEX["max"], "Lifted Index Current"
    )


def _get_vertical_velocity(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current vertical velocity from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current vertical velocity.
    """
    source_map = {
        "hrdps": (
            lambda: "hrdps" in sourceList,
            lambda: _interp_scalar(
                model_data["HRDPS_Merged"], HRDPS["vertical_velocity"], state
            ),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(
                model_data["GDPS_Merged"], GDPS["vertical_velocity"], state
            ),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(
                model_data["GFS_Merged"], GFS["vertical_velocity"], state
            ),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(
        val,
        CLIP_VERTICAL_VELOCITY["min"],
        CLIP_VERTICAL_VELOCITY["max"],
        "Vertical Velocity Current",
    )


def _get_convective_inhibition(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current convective inhibition from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current convective inhibition.
    """
    source_map = {
        "rrfs": (
            lambda: model_data.get("RRFS_Merged") is not None,
            lambda: _interp_scalar(model_data["RRFS_Merged"], RRFS["cin"], state),
        ),
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["cin"], state),
        ),
        "gfs": (
            lambda: "gfs" in sourceList,
            lambda: _interp_scalar(model_data["GFS_Merged"], GFS["cin"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    # Use np.clip instead of clipLog to prevent -999 for values above 0
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return np.clip(val, CLIP_CIN["min"], CLIP_CIN["max"])


def _get_k_index(
    sourceList,
    model_data,
    state: InterpolationState,
    lat,
    lon,
    prioritize_ai_models=False,
):
    """
    Get current K index from available sources.

    Args:
        sourceList: List of available sources.
        model_data: Dictionary of model data.
        state: Interpolation state.
        lat: Latitude.
        lon: Longitude.
        prioritize_ai_models: Whether to prioritize AI model sources.

    Returns:
        Current K index.
    """
    source_map = {
        "gdps": (
            lambda: "gdps" in sourceList,
            lambda: _interp_scalar(model_data["GDPS_Merged"], GDPS["k_index"], state),
        ),
    }

    strategies = _build_source_strategies(
        source_map,
        lat,
        lon,
        has_ecmwf=False,
        prioritize_ai_models=prioritize_ai_models,
    )
    val = _select_value(strategies, used=model_data.get("used_sources"))
    return clipLog(val, CLIP_K_INDEX["min"], CLIP_K_INDEX["max"], "K Index Current")


def use_hourly_precip_for_first_minute(
    InterPminute: np.ndarray,
    minuteItems: list,
    InterPhour: np.ndarray,
    hour_item: dict,
    hour_row: int,
) -> None:
    """Overwrite the first minute's precipitation with one hourly row, in place.

    ``currently`` copies its precipitation from the first minute. On a future
    day (#689) that minute is the wrong source: the minutely block picks one
    source per element for its whole 61-minute window, so on the day the
    shorter-range stores end it can disagree with the hourly row, which falls
    back source by source per hour; and a future day returns no minutely block.
    So the requested hour's row is copied in: the display item (intensity,
    probability, error and type as the hourly item shows them) and the SI
    columns (``InterPhour`` after the hourly block), which also back the
    rain/snow/sleet minute arrays, views of ``InterPminute``.
    """
    for key in (
        "precipIntensity",
        "precipProbability",
        "precipIntensityError",
        "precipType",
    ):
        minuteItems[0][key] = hour_item[key]
    for column in (
        "intensity",
        "prob",
        "error",
        "rain_intensity",
        "snow_intensity",
        "ice_intensity",
    ):
        InterPminute[0, DATA_MINUTELY[column]] = InterPhour[
            hour_row, DATA_HOURLY[column]
        ]


def build_current_section(
    *,
    sourceList,
    hour_array_grib: np.ndarray,
    minute_array_grib: np.ndarray,
    InterPminute: np.ndarray,
    minuteItems: list,
    minuteRainIntensity: np.ndarray,
    minuteSnowIntensity: np.ndarray,
    minuteSleetIntensity: np.ndarray,
    InterSday: np.ndarray,
    dayZeroRain: float,
    dayZeroSnow: float,
    dayZeroIce: float,
    prepAccumUnit: float,
    prepIntensityUnit: float,
    windUnit: float,
    visUnits: float,
    tempUnits: float,
    humidUnit: float,
    extraVars,
    summaryText: bool,
    translation,
    icon: str,
    unitSystem: str,
    aqiSystem: str | None = None,
    version: int,
    timeMachine: bool,
    tmExtra: bool,
    lat: float,
    lon_IN: float,
    tz_name,
    tz_offset: float,
    ETOPO: float,
    elevUnit: float,
    dataOut_rtma_ru,
    hrrrSubHInterpolation,
    HRRR_Merged,
    NBM_Merged,
    DWD_MOSMIX_Merged,
    ECMWF_Merged,
    GFS_Merged,
    ERA5_MERGED,
    logger,
    loc_tag: str,
    log_timing: Callable[[str], None] | None = None,
    include_currently: bool = True,
    prioritize_ai_models: bool = False,
    aq_inputs=None,
    inc_airqualitydetails: int = 0,
    HRDPS_Merged=None,
    GDPS_Merged=None,
    URMA_Merged=None,
    rrfsSubHInterpolation=None,
    RRFS_Merged=None,
    CFS_Merged=None,
    librewxr_data=None,
    librewxr_lightning_time=None,
    used_sources: set | None = None,
) -> CurrentSection:
    """
    Calculate the currently block and return it alongside the raw array.

    This function coordinates the retrieval of current weather conditions
    from various sources, interpolates them to the current time, and
    constructs the CurrentSection object.

    Args:
        sourceList: List of available sources.
        hour_array_grib: Hourly time array.
        minute_array_grib: Minutely time array.
        InterPminute: Minutely interpolated data.
        minuteItems: List of minute items.
        minuteRainIntensity: Minute rain intensity array.
        minuteSnowIntensity: Minute snow intensity array.
        minuteSleetIntensity: Minute sleet intensity array.
        minuteIntensity: Minute intensity array.
        minuteProbability: Minute probability array.
        minuteIntensityError: Minute intensity error array.
        now_time: Current time.
        utc_time: UTC time.
        tz_name: Timezone name.
        lat: Latitude.
        lon: Longitude.
        tempUnits: Temperature unit.
        windUnit: Wind speed unit.
        visUnits: Visibility unit.
        prepIntensityUnit: Precipitation intensity unit.
        prepAccumUnit: Precipitation accumulation unit.
        humidUnit: Humidity unit.
        extraVars: Extra variables.
        summaryText: Whether to generate summary text.
        icon: Icon set.
        translation: Translation function.
        unitSystem: Unit system.
        version: API version.
        timeMachine: Whether this is a time machine request.
        tmExtra: Extra time machine parameters.
        hrrrSubHInterpolation: HRRR sub-hourly interpolated data.
        rrfsSubHInterpolation: RRFS minutely interpolation (include=rrfs only).
        RRFS_Merged: RRFS merged data (include=rrfs only).
        CFS_Merged: CFS merged data (future days past the GFS store only),
            the last source for each field it has.
        HRRR_Merged: HRRR merged data.
        NBM_Merged: NBM merged data.
        ECMWF_Merged: ECMWF merged data.
        GFS_Merged: GFS merged data.
        ERA5_MERGED: ERA5 merged data.
        logger: Logger instance.
        loc_tag: Location tag.
        log_timing: Optional timing logger.
        include_currently: Whether to include the currently block.
        used_sources: Set the sources that supplied a currently value are added
            to (flags.sources), or None. Precipitation comes from the minutely
            block, which reports its own sources.

    Returns:
        CurrentSection object containing the current forecast.
    """
    if log_timing:
        log_timing("Current Start")

    # Calculate interpolation state
    if np.min(np.abs(hour_array_grib - minute_array_grib[0])) < 120:
        idx2 = np.argmin(np.abs(hour_array_grib - minute_array_grib[0]))
        fac1 = 0
        fac2 = 1
    else:
        idx2 = np.searchsorted(hour_array_grib, minute_array_grib[0], side="left")
        fac1 = 1 - (
            abs(minute_array_grib[0] - hour_array_grib[idx2 - 1])
            / (hour_array_grib[idx2] - hour_array_grib[idx2 - 1])
        )
        fac2 = 1 - (
            abs(minute_array_grib[0] - hour_array_grib[idx2])
            / (hour_array_grib[idx2] - hour_array_grib[idx2 - 1])
        )

    idx1 = np.max((idx2 - 1, 0))
    state = InterpolationState(idx1=idx1, idx2=idx2, fac1=fac1, fac2=fac2)

    InterPcurrent = np.zeros(shape=max(DATA_CURRENT.values()) + 1)
    InterPcurrent[DATA_CURRENT["time"]] = int(minute_array_grib[0])
    for field in ("pm25", "pm10", "o3", "no2", "so2", "co", "aqi"):
        InterPcurrent[DATA_CURRENT[field]] = np.nan

    model_data = {
        "dataOut_rtma_ru": dataOut_rtma_ru,
        "hrrrSubHInterpolation": hrrrSubHInterpolation,
        "HRRR_Merged": HRRR_Merged,
        # RRFS (include=rrfs only): the minutely block's RRFS interpolation,
        # which falls back to the hourly RRFS fields, and the merged hourly data
        "rrfsSubHInterpolation": rrfsSubHInterpolation,
        "RRFS_Merged": RRFS_Merged,
        "NBM_Merged": NBM_Merged,
        "DWD_MOSMIX_Merged": DWD_MOSMIX_Merged,
        "ECMWF_Merged": ECMWF_Merged,
        "GFS_Merged": GFS_Merged,
        "URMA_Merged": _urma_with_gfs_fallback(URMA_Merged, GFS_Merged),
        "urma_active_current": isinstance(URMA_Merged, np.ndarray)
        and np.isfinite(
            URMA_Merged[[idx1, idx2]][
                :, [URMA["temp"], URMA["humidity"], URMA["wind_u"], URMA["wind_v"]]
            ]
        ).any(),
        "ERA5_MERGED": ERA5_MERGED,
        "HRDPS_Merged": HRDPS_Merged,
        "GDPS_Merged": GDPS_Merged,
        "CFS_Merged": CFS_Merged,
        "has_hrrr_merged": (
            HRRR_Merged is not None
            and ("hrrr_0-18" in sourceList)
            and ("hrrr_18-48" in sourceList)
        ),
        "used_sources": used_sources,
    }
    # Time machine without tmextra doesn't return the UV index, CAPE or storm
    # fields, so the sources they come from don't count for flags.sources
    hidden_field_data = (
        {**model_data, "used_sources": None}
        if timeMachine and not tmExtra and used_sources is not None
        else model_data
    )

    InterPcurrent[DATA_CURRENT["temp"]] = _get_temp(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["dew"]] = _get_dew(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["humidity"]] = _get_humidity(
        sourceList,
        model_data,
        state,
        humidUnit,
        lat,
        lon_IN,
        prioritize_ai_models,
    )
    InterPcurrent[DATA_CURRENT["pressure"]] = _get_pressure(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["wind"]] = _get_wind(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["gust"]] = _get_gust(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )

    # If gust is missing/invalid, fall back to wind speed
    if np.isnan(InterPcurrent[DATA_CURRENT["gust"]]):
        InterPcurrent[DATA_CURRENT["gust"]] = InterPcurrent[DATA_CURRENT["wind"]]

    (
        InterPcurrent[DATA_CURRENT["intensity"]],
        InterPcurrent[DATA_CURRENT["rain_intensity"]],
        InterPcurrent[DATA_CURRENT["snow_intensity"]],
        InterPcurrent[DATA_CURRENT["ice_intensity"]],
        InterPcurrent[DATA_CURRENT["prob"]],
        InterPcurrent[DATA_CURRENT["error"]],
    ) = _get_intensity(sourceList, model_data, state, InterPminute, InterPcurrent)

    InterPcurrent[DATA_CURRENT["bearing"]] = _get_bearing(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["cloud"]] = _get_cloud(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["uv"]] = _get_uv(
        sourceList, hidden_field_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["station_pressure"]] = _get_station_pressure(
        sourceList,
        model_data,
        state,
        used_sources if "stationPressure" in extraVars else None,
    )
    InterPcurrent[DATA_CURRENT["vis"]] = _get_vis(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["ozone"]] = _get_ozone(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )

    # Satellite lightning (LibreWXR, never Time Machine): the nearest storm, and
    # a nearby strike makes current precipitation a thunderstorm (every version)
    lightning = (
        None
        if timeMachine
        else _get_lightning(
            librewxr_data, librewxr_lightning_time, float(minute_array_grib[0])
        )
    )
    (
        InterPcurrent[DATA_CURRENT["storm_dist"]],
        InterPcurrent[DATA_CURRENT["storm_dir"]],
    ) = _get_storm(sourceList, hidden_field_data, state, lightning)

    InterPcurrent[DATA_CURRENT["smoke"]] = _get_smoke(sourceList, model_data, state)
    # If HRRR smoke is unavailable, fall back to SILAM PM_FRP_column smoke
    # (already converted to µg/m³ in prepare_aq_inputs).
    if np.isnan(InterPcurrent[DATA_CURRENT["smoke"]]) and aq_inputs is not None:
        smoke_frp = aq_inputs.get("smoke_frp")
        if smoke_frp is not None and len(smoke_frp) > 0 and not np.isnan(smoke_frp[0]):
            if used_sources is not None:
                used_sources.add("silam")
            InterPcurrent[DATA_CURRENT["smoke"]] = clipLog(
                float(smoke_frp[0]),
                CLIP_SMOKE["min"],
                CLIP_SMOKE["max"],
                "Smoke Current",
            )
    InterPcurrent[DATA_CURRENT["solar"]] = _get_solar(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["cape"]] = _get_cape(
        sourceList, hidden_field_data, state, lat, lon_IN, prioritize_ai_models
    )

    InterPcurrent[DATA_CURRENT["apparent"]] = calculate_apparent_temperature(
        InterPcurrent[DATA_CURRENT["temp"]],
        InterPcurrent[DATA_CURRENT["humidity"]],
        InterPcurrent[DATA_CURRENT["wind"]],
        InterPcurrent[DATA_CURRENT["solar"]],
    )

    InterPcurrent[DATA_CURRENT["feels_like"]] = _get_feels_like(
        sourceList,
        model_data,
        state,
        timeMachine,
        InterPcurrent[DATA_CURRENT["apparent"]],
    )

    InterPcurrent[DATA_CURRENT["fire"]] = _get_fire(
        InterPcurrent[DATA_CURRENT["temp"]],
        InterPcurrent[DATA_CURRENT["humidity"]],
        InterPcurrent[DATA_CURRENT["wind"]],
    )

    InterPcurrent[DATA_CURRENT["lifted_index"]] = _get_lifted_index(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["k_index"]] = _get_k_index(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["vertical_velocity"]] = _get_vertical_velocity(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )
    InterPcurrent[DATA_CURRENT["convective_inhibition"]] = _get_convective_inhibition(
        sourceList, model_data, state, lat, lon_IN, prioritize_ai_models
    )

    # Populate AQ concentration fields from aq_inputs. Only version 2 responses
    # return these fields or the AQI.
    if aq_inputs is not None and version >= 2:
        # Currently is the newest RDAQA analysis at or before the requested time
        # when it is at most RDAQA_CURRENT_MAX_AGE_HOURS old: it is measured air
        # quality, where the hours around now are mostly RAQDPS's forecast (an
        # hour's analysis is posted ~40 min after it). The age is measured from
        # the analysis time itself (a grid hour is 30 min off it at fractional
        # UTC offsets), and the lead-in hours are searched too, so just after
        # local midnight the previous evening's analysis still counts.
        # Otherwise, linear interpolation between the hours around now.
        aq_idx1, aq_idx2, aq_fac1, aq_fac2 = idx1, idx2, fac1, fac2
        lead_in = aq_inputs.get("lead_in") or {}
        # An analysis hour from before the grid, as an index into the lead-in
        lead_row = None
        rdaqa_times = aq_inputs.get("rdaqa_times")
        if rdaqa_times is not None:
            request_time = minute_array_grib[0]
            # NaN (no analysis) compares False
            eligible = (rdaqa_times <= request_time) & (
                request_time - rdaqa_times <= RDAQA_CURRENT_MAX_AGE_HOURS * 3600
            )
            if eligible.any():
                newest_row = int(np.argmax(np.where(eligible, rdaqa_times, -np.inf)))
                if newest_row >= AQ_LEAD_IN_HOURS:
                    aq_idx1 = aq_idx2 = newest_row - AQ_LEAD_IN_HOURS
                    aq_fac1, aq_fac2 = 1.0, 0.0
                elif lead_in:
                    lead_row = newest_row

        def _fill_curr_aq(col_key, src_key, clip_min, clip_max):
            if lead_row is not None:
                values = lead_in.get(src_key)
                if values is not None:
                    InterPcurrent[DATA_CURRENT[col_key]] = np.clip(
                        float(values[lead_row]), clip_min, clip_max
                    )
                return
            arr = aq_inputs.get(src_key)
            if arr is not None and len(arr) > 0:
                i1 = min(aq_idx1, len(arr) - 1)
                i2 = min(aq_idx2, len(arr) - 1)
                val = float(arr[i1]) * aq_fac1 + float(arr[i2]) * aq_fac2
                InterPcurrent[DATA_CURRENT[col_key]] = np.clip(val, clip_min, clip_max)

        _fill_curr_aq("pm25", "pm25", CLIP_PM25["min"], CLIP_PM25["max"])
        _fill_curr_aq("pm10", "pm10", CLIP_PM10["min"], CLIP_PM10["max"])
        _fill_curr_aq("o3", "o3", CLIP_O3_PPB["min"], CLIP_O3_PPB["max"])
        _fill_curr_aq("no2", "no2", CLIP_NO2_PPB["min"], CLIP_NO2_PPB["max"])
        _fill_curr_aq("so2", "so2", CLIP_SO2_PPB["min"], CLIP_SO2_PPB["max"])
        _fill_curr_aq("co", "co", CLIP_CO_PPB["min"], CLIP_CO_PPB["max"])
        if used_sources is not None:
            if lead_row is not None:
                for aq_source, aq_hours in aq_inputs.get(
                    "lead_hour_sources", {}
                ).items():
                    if aq_hours[lead_row]:
                        used_sources.add(aq_source)
            else:
                for aq_source, aq_hours in aq_inputs.get("hour_sources", {}).items():
                    if aq_hours[[aq_idx1, aq_idx2]].any():
                        used_sources.add(aq_source)

        try:
            # Compute AQI using the same averaged approach as the hourly block
            # (NowCast for EPA PM2.5/PM10, rolling means for O3/CO, etc.) so
            # that the currently AQI is consistent with the hourly AQI values.
            aqi_system = aqiSystem if aqiSystem is not None else unitSystem
            if lead_row is not None:
                # The averages over the lead-in up to the analysis hour. They
                # start at the lead-in's first hour, 21-23 h earlier here, so
                # only a 24 h mean is a little short.
                lead_series = {
                    pollutant: (
                        lead_in[pollutant][: lead_row + 1]
                        if pollutant in lead_in
                        else None
                    )
                    for pollutant in ("pm25", "pm10", "o3", "no2", "so2", "co")
                }
                aqi_val = float(compute_aqi_array(aqi_system, **lead_series)[-1])
            else:
                # Every average looks backwards only, so the hours after the
                # ones used can't change them; skip computing those.
                current_hours = max(idx1, idx2, aq_idx1) + 1

                def _through_current(arr):
                    return arr[:current_hours] if arr is not None else None

                current_series = {
                    pollutant: _through_current(aq_inputs.get(pollutant))
                    for pollutant in ("pm25", "pm10", "o3", "no2", "so2", "co")
                }
                # The hourly block computed the same averages from clipped
                # concentrations. Where clipping changed nothing in these hours,
                # which is nearly always, its AQI is this one and saves ~0.6 ms.
                hourly_aqi, hourly_series = aq_inputs.get("hourly_aqi", (None, None))
                if hourly_aqi is not None and all(
                    series is not None
                    and np.array_equal(
                        series,
                        hourly_series[pollutant][:current_hours],
                        equal_nan=True,
                    )
                    for pollutant, series in current_series.items()
                ):
                    aqi_arr = hourly_aqi[:current_hours]
                else:
                    aqi_arr = compute_aqi_with_lead_in(
                        aqi_system, aq_inputs.get("lead_in"), **current_series
                    )
                if len(aqi_arr) > 0:
                    aqi_idx1 = min(aq_idx1, len(aqi_arr) - 1)
                    aqi_idx2 = min(aq_idx2, len(aqi_arr) - 1)
                    aqi_val = (
                        float(aqi_arr[aqi_idx1]) * aq_fac1
                        + float(aqi_arr[aqi_idx2]) * aq_fac2
                    )
                else:
                    aqi_val = float("nan")
            if not np.isnan(aqi_val):
                # Israel AQI has a scale of -400 to 100, so we need to clip it differently than the standard AQI scale of 0-500.
                if aqiSystem == "il":
                    InterPcurrent[DATA_CURRENT["aqi"]] = np.clip(
                        aqi_val, CLIP_IL_AQI["min"], CLIP_IL_AQI["max"]
                    )
                else:
                    InterPcurrent[DATA_CURRENT["aqi"]] = np.clip(
                        aqi_val, CLIP_AQI["min"], CLIP_AQI["max"]
                    )
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            # Current AQI computation is non-fatal; log for observability
            logger.debug("Current AQI computation failed: %s", exc)

    curr_temp_si = InterPcurrent[DATA_CURRENT["temp"]]
    curr_dew_si = InterPcurrent[DATA_CURRENT["dew"]]
    curr_wind_si = InterPcurrent[DATA_CURRENT["wind"]]
    curr_vis_si = InterPcurrent[DATA_CURRENT["vis"]]

    if tempUnits == 0:
        curr_temp_display = np.round(
            (InterPcurrent[DATA_CURRENT["temp"]]) * 9 / 5 + 32, 2
        )
        curr_apparent_display = np.round(
            (InterPcurrent[DATA_CURRENT["apparent"]]) * 9 / 5 + 32,
            2,
        )
        curr_dew_display = np.round(
            (InterPcurrent[DATA_CURRENT["dew"]]) * 9 / 5 + 32, 2
        )
        curr_feels_like_display = np.round(
            (InterPcurrent[DATA_CURRENT["feels_like"]]) * 9 / 5 + 32,
            2,
        )
    else:
        curr_temp_display = np.round(InterPcurrent[DATA_CURRENT["temp"]], 2)
        curr_apparent_display = np.round(InterPcurrent[DATA_CURRENT["apparent"]], 2)
        curr_dew_display = np.round(InterPcurrent[DATA_CURRENT["dew"]], 2)
        curr_feels_like_display = np.round(InterPcurrent[DATA_CURRENT["feels_like"]], 2)

    curr_storm_dist_display = np.round(
        InterPcurrent[DATA_CURRENT["storm_dist"]] * visUnits, 2
    )
    curr_rain_intensity_display = np.round(
        InterPcurrent[DATA_CURRENT["rain_intensity"]] * prepIntensityUnit, 4
    )
    curr_snow_intensity_display = np.round(
        InterPcurrent[DATA_CURRENT["snow_intensity"]] * prepIntensityUnit, 4
    )
    curr_ice_intensity_display = np.round(
        InterPcurrent[DATA_CURRENT["ice_intensity"]] * prepIntensityUnit, 4
    )
    curr_pressure_display = np.round(InterPcurrent[DATA_CURRENT["pressure"]] / 100, 2)
    curr_wind_display = np.round(InterPcurrent[DATA_CURRENT["wind"]] * windUnit, 2)
    curr_gust_display = np.round(InterPcurrent[DATA_CURRENT["gust"]] * windUnit, 2)
    curr_vis_display = np.round(InterPcurrent[DATA_CURRENT["vis"]] * visUnits, 2)
    curr_station_pressure_display = np.round(
        InterPcurrent[DATA_CURRENT["station_pressure"]] / 100, 2
    )

    curr_humidity_display = np.round(InterPcurrent[DATA_CURRENT["humidity"]], 2)
    curr_cloud_display = np.round(InterPcurrent[DATA_CURRENT["cloud"]], 2)
    curr_uv_display = np.round(InterPcurrent[DATA_CURRENT["uv"]], 2)
    curr_ozone_display = np.round(InterPcurrent[DATA_CURRENT["ozone"]], 2)
    curr_smoke_display = np.round(InterPcurrent[DATA_CURRENT["smoke"]], 2)
    curr_fire_display = np.round(InterPcurrent[DATA_CURRENT["fire"]], 2)
    curr_solar_display = np.round(InterPcurrent[DATA_CURRENT["solar"]], 2)
    bearing_val = np.mod(InterPcurrent[DATA_CURRENT["bearing"]], 360)
    curr_bearing_display = (
        int(np.round(bearing_val, 0)) if not np.isnan(bearing_val) else np.nan
    )
    curr_cape_display = (
        int(np.round(InterPcurrent[DATA_CURRENT["cape"]], 0))
        if not np.isnan(InterPcurrent[DATA_CURRENT["cape"]])
        else np.nan
    )
    curr_lifted_index_display = (
        int(np.round(InterPcurrent[DATA_CURRENT["lifted_index"]], 0))
        if not np.isnan(InterPcurrent[DATA_CURRENT["lifted_index"]])
        else np.nan
    )
    curr_k_index_display = (
        int(np.round(InterPcurrent[DATA_CURRENT["k_index"]], 0))
        if not np.isnan(InterPcurrent[DATA_CURRENT["k_index"]])
        else np.nan
    )
    curr_vertical_velocity_display = (
        np.round(InterPcurrent[DATA_CURRENT["vertical_velocity"]], 2)
        if not np.isnan(InterPcurrent[DATA_CURRENT["vertical_velocity"]])
        else np.nan
    )
    curr_convective_inhibition_display = (
        int(np.round(InterPcurrent[DATA_CURRENT["convective_inhibition"]], 0))
        if not np.isnan(InterPcurrent[DATA_CURRENT["convective_inhibition"]])
        else np.nan
    )

    dayZeroIce = float(np.round(dayZeroIce * prepAccumUnit, 4))
    dayZeroRain = float(np.round(dayZeroRain * prepAccumUnit, 4))
    dayZeroSnow = float(np.round(dayZeroSnow * prepAccumUnit, 4))

    cText, cIcon = get_legacy_current_summary(
        minuteItems,
        prepIntensityUnit,
        InterPcurrent,
        InterSday,
    )

    if log_timing:
        log_timing("Object Start")

    InterPcurrent[DATA_CURRENT["rain_intensity"]] = minuteRainIntensity[0]
    InterPcurrent[DATA_CURRENT["snow_intensity"]] = minuteSnowIntensity[0]
    InterPcurrent[DATA_CURRENT["ice_intensity"]] = minuteSleetIntensity[0]

    InterPcurrent[((InterPcurrent > -0.01) & (InterPcurrent < 0.01))] = 0

    currently = {}
    currently["time"] = int(minute_array_grib[0])
    currently["summary"] = cText
    currently["icon"] = cIcon
    currently["nearestStormDistance"] = curr_storm_dist_display
    currently["nearestStormBearing"] = (
        int(InterPcurrent[DATA_CURRENT["storm_dir"]])
        if not np.isnan(InterPcurrent[DATA_CURRENT["storm_dir"]])
        else np.nan
    )
    # Recent satellite strikes within 15 km; missing outside satellite coverage.
    # Time Machine has no satellite lightning, so it never gets the field.
    if not timeMachine:
        currently["lightningCount"] = (
            int(lightning[2])
            if lightning is not None and np.isfinite(lightning[2])
            else np.nan
        )
    currently["precipIntensity"] = minuteItems[0]["precipIntensity"]
    currently["precipProbability"] = minuteItems[0]["precipProbability"]
    currently["precipIntensityError"] = minuteItems[0]["precipIntensityError"]
    currently["precipType"] = minuteItems[0]["precipType"]
    currently["rainIntensity"] = curr_rain_intensity_display
    currently["snowIntensity"] = curr_snow_intensity_display
    currently["iceIntensity"] = curr_ice_intensity_display
    currently["temperature"] = curr_temp_display
    currently["apparentTemperature"] = curr_apparent_display
    currently["dewPoint"] = curr_dew_display
    currently["humidity"] = curr_humidity_display
    currently["pressure"] = curr_pressure_display
    currently["windSpeed"] = curr_wind_display
    currently["windGust"] = curr_gust_display
    currently["windBearing"] = curr_bearing_display
    currently["cloudCover"] = curr_cloud_display
    currently["uvIndex"] = curr_uv_display
    currently["visibility"] = curr_vis_display
    currently["ozone"] = curr_ozone_display
    currently["smoke"] = curr_smoke_display
    currently["fireIndex"] = curr_fire_display
    currently["feelsLike"] = curr_feels_like_display
    currently["currentDayIce"] = dayZeroIce
    currently["currentDayLiquid"] = dayZeroRain
    currently["currentDaySnow"] = dayZeroSnow
    currently["solar"] = curr_solar_display
    currently["cape"] = curr_cape_display
    currently["liftedIndex"] = curr_lifted_index_display
    currently["kIndex"] = curr_k_index_display
    currently["verticalVelocity"] = curr_vertical_velocity_display
    currently["convectiveInhibition"] = curr_convective_inhibition_display

    if version >= 2:
        curr_aqi_raw = InterPcurrent[DATA_CURRENT["aqi"]]
        currently["airQualityIndex"] = (
            round(float(curr_aqi_raw)) if not np.isnan(curr_aqi_raw) else np.nan
        )
        if inc_airqualitydetails:

            def _curr_aq_val(col_key, decimals=1):
                v = InterPcurrent[DATA_CURRENT[col_key]]
                return float(round(float(v), decimals)) if not np.isnan(v) else np.nan

            currently["pm25"] = _curr_aq_val("pm25")
            currently["pm10"] = _curr_aq_val("pm10")
            currently["ozoneConcentration"] = _curr_aq_val("o3")
            currently["no2Concentration"] = _curr_aq_val("no2")
            currently["so2Concentration"] = _curr_aq_val("so2")
            currently["coConcentration"] = _curr_aq_val("co")

    if "stationPressure" in extraVars:
        currently["stationPressure"] = curr_station_pressure_display

    if InterPcurrent[DATA_CURRENT["time"]] < InterSday[0, DATA_DAY["sunrise"]]:
        currentDay = False
    elif (
        InterPcurrent[DATA_CURRENT["time"]] > InterSday[0, DATA_DAY["sunrise"]]
        and InterPcurrent[DATA_CURRENT["time"]] < InterSday[0, DATA_DAY["sunset"]]
    ):
        currentDay = True
    elif InterPcurrent[DATA_CURRENT["time"]] > InterSday[0, DATA_DAY["sunset"]]:
        currentDay = False
    else:
        currentDay = True

    currently_si = dict(currently)
    currently_si["icon"] = currently["icon"]
    currently_si["precipType"] = currently["precipType"]
    currently_si["windSpeed"] = curr_wind_si
    currently_si["visibility"] = curr_vis_si
    currently_si["temperature"] = curr_temp_si
    currently_si["dewPoint"] = curr_dew_si
    currently_si["cloudCover"] = InterPcurrent[DATA_CURRENT["cloud"]]
    currently_si["humidity"] = InterPcurrent[DATA_CURRENT["humidity"]]
    currently_si["smoke"] = InterPcurrent[DATA_CURRENT["smoke"]]
    currently_si["cape"] = InterPcurrent[DATA_CURRENT["cape"]]
    currently_si["rainIntensity"] = InterPcurrent[DATA_CURRENT["rain_intensity"]]
    currently_si["snowIntensity"] = InterPcurrent[DATA_CURRENT["snow_intensity"]]
    currently_si["iceIntensity"] = InterPcurrent[DATA_CURRENT["ice_intensity"]]
    currently_si["liquidAccumulation"] = 0
    currently_si["snowAccumulation"] = 0
    currently_si["iceAccumulation"] = 0

    try:
        # Always calculate text for translation, even if not used in currently block, to ensure translation keys are generated for all scenarios.
        currentText, currentIcon = calculate_text(
            currently_si,
            currentDay,
            "current",
            icon,
            lightning_nearby=lightning is not None
            and lightning[0] <= LIGHTNING_THUNDERSTORM_DISTANCE_M,
        )
    except Exception:
        logger.exception("CURRENTLY TEXT GEN ERROR %s", loc_tag)

    if include_currently:
        try:
            if summaryText:
                currently["summary"] = translation.translate(["title", currentText])
                currently["icon"] = currentIcon
        except Exception:
            logger.exception("CURRENTLY TEXT GEN ERROR %s", loc_tag)

    return CurrentSection(
        currently=currently,
        interp_current=InterPcurrent,
        hour_rows=[int(row) for row, share in ((idx1, fac1), (idx2, fac2)) if share],
    )
