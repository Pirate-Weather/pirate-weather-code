"""Hourly computation and object construction helpers."""

from __future__ import annotations

import logging
import math
from operator import itemgetter

import numpy as np

from API.api_utils import (
    _safe_int,
    calculate_apparent_temperature,
    clipLog,
    wet_bulb_snow_mask,
    zero_small_values,
)
from API.constants.api_const import (
    PRECIP_ACCUM_NOISE_THRESHOLD,
    PRECIP_IDX,
    PRECIP_NOISE_THRESHOLD_MMH,
    PRECIP_PROB_NOISE_THRESHOLD,
    PRECIP_TYPE_DISPLAY,
    PRECIP_TYPES,
    ROUNDING_RULES,
    TEMP_THRESHOLD_SNOW_C,
)
from API.constants.aqi_const import compute_aqi_with_lead_in
from API.constants.clip_const import (
    CLIP_AQI,
    CLIP_CAPE,
    CLIP_CIN,
    CLIP_CLOUD,
    CLIP_CO_PPB,
    CLIP_FEELS_LIKE,
    CLIP_FIRE,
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
    CLIP_PROB,
    CLIP_SMOKE,
    CLIP_SO2_PPB,
    CLIP_SOLAR,
    CLIP_TEMP,
    CLIP_UV,
    CLIP_VERTICAL_VELOCITY,
    CLIP_VIS,
    CLIP_WIND,
)
from API.constants.forecast_const import DATA_DAY, DATA_HOURLY
from API.legacy.hourly import apply_legacy_hourly_text
from API.PirateText import calculate_text
from API.PirateTextHelper import estimate_snow_height
from API.utils.fire import calculate_fosberg_fire_index

logger = logging.getLogger(__name__)


def _first_available(stack, sources, used_hours):
    """Per hour, the first non-NaN column of a source stack (its priority order).

    ``sources`` gives each column's source as a column of ``used_hours``, the
    C-contiguous (hours, USED_SOURCE_KEYS) mask of the sources that supplied an
    hour's value (flags.sources); either None skips that bookkeeping.
    """
    first = np.argmin(np.isnan(stack), axis=1)
    rows = np.arange(stack.shape[0])
    # The same values as np.choose(first, stack.T), and faster
    values = stack[rows, first]
    if used_hours is not None and sources:
        # Flat indices into the (contiguous) mask, one write for the hours
        # that have a value
        flat_index = rows * used_hours.shape[1] + np.asarray(sources)[first]
        used_hours.reshape(-1)[flat_index[~np.isnan(values)]] = True
    return values


def _calculate_intensity_prob(
    hour_array_grib,
    InterPhour,
    prcipType_inputs,
    prcipIntensity_inputs,
    prcipProbability_inputs,
    input_sources,
    used_hours,
):
    """
    Calculate precipitation intensity and probability.

    Args:
        hour_array_grib: GRIB hour array.
        InterPhour: Hourly interpolated data.
        prcipType_inputs: Precipitation type inputs.
        prcipIntensity_inputs: Precipitation intensity inputs.
        prcipProbability_inputs: Precipitation probability inputs.
        input_sources: Each stack's column sources (``prepare_data_inputs``).
        used_hours: Per-hour source usage mask to mark, or None.
    """
    InterPhour[:, DATA_HOURLY["intensity"]] = _first_available(
        prcipIntensity_inputs, input_sources.get("prcipIntensity_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["intensity"]] = np.maximum(
        InterPhour[:, DATA_HOURLY["intensity"]], 0
    )
    InterPhour[:, DATA_HOURLY["intensity"]] = zero_small_values(
        InterPhour[:, DATA_HOURLY["intensity"]], threshold=PRECIP_NOISE_THRESHOLD_MMH
    )
    InterPhour[:, DATA_HOURLY["type"]] = np.choose(
        np.argmin(np.isnan(prcipIntensity_inputs), axis=1), prcipType_inputs.T
    )

    InterPhour[:, DATA_HOURLY["prob"]] = _first_available(
        prcipProbability_inputs,
        input_sources.get("prcipProbability_inputs"),
        used_hours,
    )
    InterPhour[:, DATA_HOURLY["prob"]] = clipLog(
        InterPhour[:, DATA_HOURLY["prob"]],
        CLIP_PROB["min"],
        CLIP_PROB["max"],
        "Precipitation Probability Hour",
    )
    InterPhour[:, DATA_HOURLY["prob"]] = zero_small_values(
        InterPhour[:, DATA_HOURLY["prob"]], threshold=PRECIP_PROB_NOISE_THRESHOLD
    )
    InterPhour[InterPhour[:, DATA_HOURLY["prob"]] == 0, 2] = 0


def _process_input_vars(
    InterPhour,
    error_inputs,
    temperature_inputs,
    dew_inputs,
    humidity_inputs,
    pressure_inputs,
    wind_inputs,
    gust_inputs,
    bearing_inputs,
    cloud_inputs,
    uv_inputs,
    vis_inputs,
    ozone_inputs,
    smoke_inputs,
    accum_inputs,
    nearstorm_inputs,
    fire_inputs,
    solar_inputs,
    cape_inputs,
    feels_like_inputs,
    station_pressure_inputs,
    humidUnit,
    lifted_index_inputs,
    vertical_velocity_inputs,
    convective_inhibition_inputs,
    k_index_inputs,
    input_sources,
    used_hours,
):
    """
    Process input variables and populate InterPhour.

    Args:
        InterPhour: Hourly interpolated data.
        error_inputs: Error inputs.
        temperature_inputs: Temperature inputs.
        dew_inputs: Dew point inputs.
        humidity_inputs: Humidity inputs.
        pressure_inputs: Pressure inputs.
        wind_inputs: Wind speed inputs.
        gust_inputs: Wind gust inputs.
        bearing_inputs: Wind bearing inputs.
        cloud_inputs: Cloud cover inputs.
        uv_inputs: UV index inputs.
        vis_inputs: Visibility inputs.
        ozone_inputs: Ozone inputs.
        smoke_inputs: Smoke inputs.
        accum_inputs: Accumulation inputs.
        nearstorm_inputs: Near storm inputs.
        fire_inputs: Fire index inputs.
        solar_inputs: Solar inputs.
        cape_inputs: CAPE inputs.
        feels_like_inputs: Feels like temperature inputs.
        station_pressure_inputs: Station pressure inputs.
        humidUnit: Humidity unit.
        input_sources: Each stack's column sources (``prepare_data_inputs``).
        used_hours: Per-hour source usage mask to mark, or None.
    """
    InterPhour[:, DATA_HOURLY["error"]] = _first_available(
        error_inputs, input_sources.get("error_inputs"), used_hours
    )

    InterPhour[:, DATA_HOURLY["temp"]] = _first_available(
        temperature_inputs, input_sources.get("temperature_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["temp"]] = clipLog(
        InterPhour[:, DATA_HOURLY["temp"]],
        CLIP_TEMP["min"],
        CLIP_TEMP["max"],
        "Temperature Hour",
    )

    InterPhour[:, DATA_HOURLY["dew"]] = _first_available(
        dew_inputs, input_sources.get("dew_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["dew"]] = clipLog(
        InterPhour[:, DATA_HOURLY["dew"]],
        CLIP_TEMP["min"],
        CLIP_TEMP["max"],
        "Dew Point Hour",
    )

    InterPhour[:, DATA_HOURLY["humidity"]] = _first_available(
        humidity_inputs, input_sources.get("humidity_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["humidity"]] = (
        InterPhour[:, DATA_HOURLY["humidity"]] * humidUnit
    )
    InterPhour[:, DATA_HOURLY["humidity"]] = clipLog(
        InterPhour[:, DATA_HOURLY["humidity"]],
        CLIP_HUMIDITY["min"],
        CLIP_HUMIDITY["max"],
        "Humidity Hour",
    )

    InterPhour[:, DATA_HOURLY["pressure"]] = _first_available(
        pressure_inputs, input_sources.get("pressure_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["pressure"]] = clipLog(
        InterPhour[:, DATA_HOURLY["pressure"]],
        CLIP_PRESSURE["min"],
        CLIP_PRESSURE["max"],
        "Pressure Hour",
    )

    InterPhour[:, DATA_HOURLY["wind"]] = _first_available(
        wind_inputs, input_sources.get("wind_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["wind"]] = clipLog(
        InterPhour[:, DATA_HOURLY["wind"]],
        CLIP_WIND["min"],
        CLIP_WIND["max"],
        "Wind Speed Hour",
    )

    InterPhour[:, DATA_HOURLY["gust"]] = _first_available(
        gust_inputs, input_sources.get("gust_inputs"), used_hours
    )
    # If gust is still NaN, fall back to wind speed
    gust_nan_mask = np.isnan(InterPhour[:, DATA_HOURLY["gust"]])
    InterPhour[gust_nan_mask, DATA_HOURLY["gust"]] = InterPhour[
        gust_nan_mask, DATA_HOURLY["wind"]
    ]
    InterPhour[:, DATA_HOURLY["gust"]] = clipLog(
        InterPhour[:, DATA_HOURLY["gust"]],
        CLIP_WIND["min"],
        CLIP_WIND["max"],
        "Wind Gust Hour",
    )

    InterPhour[:, DATA_HOURLY["bearing"]] = _first_available(
        bearing_inputs, input_sources.get("bearing_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["bearing"]] = np.mod(
        InterPhour[:, DATA_HOURLY["bearing"]], 360
    )

    InterPhour[:, DATA_HOURLY["cloud"]] = _first_available(
        cloud_inputs, input_sources.get("cloud_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["cloud"]] = clipLog(
        InterPhour[:, DATA_HOURLY["cloud"]],
        CLIP_CLOUD["min"],
        CLIP_CLOUD["max"],
        "Cloud Cover Hour",
    )

    InterPhour[:, DATA_HOURLY["uv"]] = _first_available(
        uv_inputs, input_sources.get("uv_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["uv"]] = clipLog(
        InterPhour[:, DATA_HOURLY["uv"]],
        CLIP_UV["min"],
        CLIP_UV["max"],
        "UV Index Hour",
    )

    InterPhour[:, DATA_HOURLY["vis"]] = np.clip(
        _first_available(vis_inputs, input_sources.get("vis_inputs"), used_hours),
        CLIP_VIS["min"],
        CLIP_VIS["max"],
    )

    InterPhour[:, DATA_HOURLY["ozone"]] = _first_available(
        ozone_inputs, input_sources.get("ozone_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["ozone"]] = clipLog(
        InterPhour[:, DATA_HOURLY["ozone"]],
        CLIP_OZONE["min"],
        CLIP_OZONE["max"],
        "Ozone Hour",
    )

    InterPhour[:, DATA_HOURLY["smoke"]] = _first_available(
        smoke_inputs, input_sources.get("smoke_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["smoke"]] = clipLog(
        InterPhour[:, DATA_HOURLY["smoke"]],
        CLIP_SMOKE["min"],
        CLIP_SMOKE["max"],
        "Air quality Hour",
    )

    InterPhour[:, DATA_HOURLY["accum"]] = _first_available(
        accum_inputs, input_sources.get("accum_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["accum"]] = zero_small_values(
        InterPhour[:, DATA_HOURLY["accum"]], threshold=PRECIP_ACCUM_NOISE_THRESHOLD
    )
    InterPhour[:, DATA_HOURLY["storm_dist"]] = _first_available(
        nearstorm_inputs["dist"], input_sources.get("nearstorm_dist"), used_hours
    )
    InterPhour[:, DATA_HOURLY["storm_dir"]] = _first_available(
        nearstorm_inputs["dir"], input_sources.get("nearstorm_dir"), used_hours
    )
    InterPhour[:, DATA_HOURLY["fire"]] = _first_available(
        fire_inputs, input_sources.get("fire_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["fire"]] = clipLog(
        InterPhour[:, DATA_HOURLY["fire"]],
        CLIP_FIRE["min"],
        CLIP_FIRE["max"],
        "Fire Index Hour",
    )
    InterPhour[:, DATA_HOURLY["solar"]] = _first_available(
        solar_inputs, input_sources.get("solar_inputs"), used_hours
    )
    # Clip solar to var range
    InterPhour[:, DATA_HOURLY["solar"]] = clipLog(
        InterPhour[:, DATA_HOURLY["solar"]],
        CLIP_SOLAR["min"],
        CLIP_SOLAR["max"],
        "Solar Hour",
    )
    InterPhour[:, DATA_HOURLY["cape"]] = _first_available(
        cape_inputs, input_sources.get("cape_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["cape"]] = clipLog(
        InterPhour[:, DATA_HOURLY["cape"]],
        CLIP_CAPE["min"],
        CLIP_CAPE["max"],
        "CAPE Hour",
    )
    InterPhour[:, DATA_HOURLY["feels_like"]] = _first_available(
        feels_like_inputs, input_sources.get("feels_like_inputs"), used_hours
    )
    InterPhour[:, DATA_HOURLY["feels_like"]] = np.clip(
        InterPhour[:, DATA_HOURLY["feels_like"]],
        CLIP_FEELS_LIKE["min"],
        CLIP_FEELS_LIKE["max"],
    )

    if station_pressure_inputs is not None:
        InterPhour[:, DATA_HOURLY["station_pressure"]] = _first_available(
            station_pressure_inputs,
            input_sources.get("station_pressure_inputs"),
            used_hours,
        )

    if lifted_index_inputs is not None:
        InterPhour[:, DATA_HOURLY["lifted_index"]] = _first_available(
            lifted_index_inputs, input_sources.get("lifted_index_inputs"), used_hours
        )

        InterPhour[:, DATA_HOURLY["lifted_index"]] = clipLog(
            InterPhour[:, DATA_HOURLY["lifted_index"]],
            CLIP_LIFTED_INDEX["min"],
            CLIP_LIFTED_INDEX["max"],
            "Lifted Index Hour",
        )

    if vertical_velocity_inputs is not None:
        InterPhour[:, DATA_HOURLY["vertical_velocity"]] = _first_available(
            vertical_velocity_inputs,
            input_sources.get("vertical_velocity_inputs"),
            used_hours,
        )

        InterPhour[:, DATA_HOURLY["vertical_velocity"]] = clipLog(
            InterPhour[:, DATA_HOURLY["vertical_velocity"]],
            CLIP_VERTICAL_VELOCITY["min"],
            CLIP_VERTICAL_VELOCITY["max"],
            "Vertical Velocity Hour",
        )

    if convective_inhibition_inputs is not None:
        InterPhour[:, DATA_HOURLY["convective_inhibition"]] = _first_available(
            convective_inhibition_inputs,
            input_sources.get("convective_inhibition_inputs"),
            used_hours,
        )

        # Use np.clip instead of clipLog to prevent -999 for values above 0
        InterPhour[:, DATA_HOURLY["convective_inhibition"]] = np.clip(
            InterPhour[:, DATA_HOURLY["convective_inhibition"]],
            CLIP_CIN["min"],
            CLIP_CIN["max"],
        )

    if k_index_inputs is not None:
        InterPhour[:, DATA_HOURLY["k_index"]] = _first_available(
            k_index_inputs, input_sources.get("k_index_inputs"), used_hours
        )

        InterPhour[:, DATA_HOURLY["k_index"]] = clipLog(
            InterPhour[:, DATA_HOURLY["k_index"]],
            CLIP_K_INDEX["min"],
            CLIP_K_INDEX["max"],
            "K-Index Hour",
        )


def _mixed_ensemble_shares(InterPhour, ensemble_precip_rates):
    """The rows of mixed GEPS and REPS hours, and each one's share of the hour's
    precipitation by type, from that model's type mean rates.

    ``ensemble_precip_rates`` is (hours, 4) in ENSEMBLE_COMPONENT_TYPES order
    (snow, ice pellets, freezing rain, rain), NaN where the hour's intensity came
    from another model (``prepare_data_inputs``). Rain at or below
    TEMP_THRESHOLD_SNOW_C counts as freezing rain, as in rain-typed hours. The
    shares are keyed "rain", "snow", "ice" (ice pellets plus freezing rain, the
    ice accumulation) and "freezing_rain".
    """
    if ensemble_precip_rates is None:
        return np.empty(0, dtype=int), {}
    total_rate = ensemble_precip_rates.sum(axis=1)
    rows = np.flatnonzero(
        (InterPhour[:, DATA_HOURLY["type"]] == PRECIP_IDX["mixed"]) & (total_rate > 0)
    )
    snow, ice_pellets, freezing_rain, rain = (
        ensemble_precip_rates[rows] / total_rate[rows, np.newaxis]
    ).T
    freezing = InterPhour[rows, DATA_HOURLY["temp"]] <= TEMP_THRESHOLD_SNOW_C
    freezing_rain = np.where(freezing, freezing_rain + rain, freezing_rain)
    rain = np.where(freezing, 0.0, rain)
    return rows, {
        "rain": rain,
        "snow": snow,
        "ice": ice_pellets + freezing_rain,
        "freezing_rain": freezing_rain,
    }


def _calculate_derived_metrics(
    InterPhour,
    hourlyDayIndex,
    baseTimeOffset,
    timeMachine,
    urma_hour_mask=None,
    currentHourOffset=None,
    ensemble_precip_rates=None,
):
    """
    Calculate derived metrics like apparent temperature and accumulation.

    Args:
        InterPhour: Hourly interpolated data.
        hourlyDayIndex: Hourly day index.
        baseTimeOffset: First hour row returned; precipitation before it is zeroed.
        timeMachine: Whether this is a time machine request.
        urma_hour_mask: Hours where URMA (or the hourly RTMA filling it) supplied the
            temperature, humidity or wind.
        currentHourOffset: Hour row of the requested time, where the day-zero
            (currentDay*) totals stop; defaults to baseTimeOffset. A future day
            starts its rows at midnight but totals up to the requested hour.
        ensemble_precip_rates: (hours, 4) GEPS/REPS type mean rates for the
            hours they supplied, to split mixed hours (_mixed_ensemble_shares).

    Returns:
        Tuple containing day zero rain, snow, and ice accumulation.
    """
    InterPhour[:, DATA_HOURLY["apparent"]] = calculate_apparent_temperature(
        InterPhour[:, DATA_HOURLY["temp"]],
        InterPhour[:, DATA_HOURLY["humidity"]],
        InterPhour[:, DATA_HOURLY["wind"]],
        solar=InterPhour[:, DATA_HOURLY["solar"]],
    )
    if timeMachine and urma_hour_mask is not None:
        use_urma = urma_hour_mask & np.isfinite(InterPhour[:, DATA_HOURLY["apparent"]])
        InterPhour[use_urma, DATA_HOURLY["feels_like"]] = InterPhour[
            use_urma, DATA_HOURLY["apparent"]
        ]
    InterPhour[:, DATA_HOURLY["fire"]] = calculate_fosberg_fire_index(
        InterPhour[:, DATA_HOURLY["temp"]],
        InterPhour[:, DATA_HOURLY["humidity"]],
        InterPhour[:, DATA_HOURLY["wind"]],
    )

    # Hours with intensity but no type (unmapped or missing WMO codes, or a
    # model without a type) are rain or snow by 2 m wet bulb; sleet and freezing
    # rain are left to the models that forecast them (wet_bulb_snow_mask).
    mask = (InterPhour[:, DATA_HOURLY["type"]] == PRECIP_IDX["none"]) & (
        InterPhour[:, DATA_HOURLY["intensity"]] > 0
    )
    InterPhour[mask, DATA_HOURLY["type"]] = np.where(
        wet_bulb_snow_mask(
            InterPhour[mask, DATA_HOURLY["temp"]],
            InterPhour[mask, DATA_HOURLY["dew"]],
        ),
        PRECIP_IDX["snow"],
        PRECIP_IDX["rain"],
    )

    # Convert rain to ice (freezing rain) when temperature is at or below -1°C
    # This handles cases where models explicitly report liquid precipitation (rain)
    # but temperature indicates it should be frozen. This is a correction for model
    # output, not a fallback like the above logic for "none" types.
    # Meteorologically, rain at temps <= -1°C is freezing rain (supercooled liquid).
    freezing_rain_mask = (InterPhour[:, DATA_HOURLY["type"]] == PRECIP_IDX["rain"]) & (
        InterPhour[:, DATA_HOURLY["temp"]] <= TEMP_THRESHOLD_SNOW_C
    )
    InterPhour[freezing_rain_mask, DATA_HOURLY["type"]] = PRECIP_IDX["ice"]

    InterPhour[:, DATA_HOURLY["rain"]] = 0
    InterPhour[:, DATA_HOURLY["snow"]] = 0
    InterPhour[:, DATA_HOURLY["ice"]] = 0

    InterPhour[InterPhour[:, DATA_HOURLY["type"]] == 4, DATA_HOURLY["rain"]] = (
        InterPhour[InterPhour[:, DATA_HOURLY["type"]] == 4, DATA_HOURLY["accum"]]
    )

    snow_indices = np.where(InterPhour[:, DATA_HOURLY["type"]] == 1)[0]
    if snow_indices.size > 0:
        liquid_mm = InterPhour[snow_indices, DATA_HOURLY["accum"]]
        temp_c = InterPhour[snow_indices, DATA_HOURLY["temp"]]
        wind_mps = InterPhour[snow_indices, DATA_HOURLY["wind"]]
        snow_mm_values = estimate_snow_height(liquid_mm, temp_c, wind_mps)
        InterPhour[snow_indices, DATA_HOURLY["snow"]] = snow_mm_values

    # Mixed hours without type rates to split by count as ice with sleet and
    # freezing rain rather than being dropped
    ice_type_mask = np.isin(
        InterPhour[:, DATA_HOURLY["type"]],
        (PRECIP_IDX["ice"], PRECIP_IDX["sleet"], PRECIP_IDX["mixed"]),
    )
    InterPhour[ice_type_mask, DATA_HOURLY["ice"]] = InterPhour[
        ice_type_mask, DATA_HOURLY["accum"]
    ]

    # GEPS and REPS hours whose members split between types arrive as mixed with
    # one accumulation; it is shared between rain, snow and ice by the model's
    # type means. The hour keeps the "mixed" label.
    mixed_rows, mixed_shares = _mixed_ensemble_shares(InterPhour, ensemble_precip_rates)
    InterPhour[:, DATA_HOURLY["mixed_freezing_rain"]] = 0
    if mixed_rows.size > 0:
        mixed_accum = InterPhour[mixed_rows, DATA_HOURLY["accum"]]
        InterPhour[mixed_rows, DATA_HOURLY["rain"]] = mixed_accum * mixed_shares["rain"]
        # Only rows with a snow share get a snow depth: the density estimate is
        # NaN when temperature or wind is missing, which would turn a zero share
        # into NaN snow in the hourly and daily totals.
        has_snow = mixed_shares["snow"] > 0
        if np.any(has_snow):
            snow_rows = mixed_rows[has_snow]
            InterPhour[snow_rows, DATA_HOURLY["snow"]] = estimate_snow_height(
                mixed_accum[has_snow] * mixed_shares["snow"][has_snow],
                InterPhour[snow_rows, DATA_HOURLY["temp"]],
                InterPhour[snow_rows, DATA_HOURLY["wind"]],
            )
        InterPhour[mixed_rows, DATA_HOURLY["ice"]] = mixed_accum * mixed_shares["ice"]
        InterPhour[mixed_rows, DATA_HOURLY["mixed_freezing_rain"]] = (
            mixed_accum * mixed_shares["freezing_rain"]
        )

    InterPhour[:, DATA_HOURLY["intensity"]] = np.maximum(
        InterPhour[:, DATA_HOURLY["intensity"]], 0
    )

    # When accumulation exists but intensity is very small (especially for ECMWF),
    # derive intensity from accumulation. For hourly data, accumulation represents
    # the total precipitation over the hour, which can be used as a rate estimate (mm/h).
    # This handles cases where models provide accumulation but not intensity.
    missing_intensity_mask = (
        InterPhour[:, DATA_HOURLY["intensity"]] < PRECIP_NOISE_THRESHOLD_MMH
    ) & (InterPhour[:, DATA_HOURLY["accum"]] > PRECIP_ACCUM_NOISE_THRESHOLD)
    InterPhour[missing_intensity_mask, DATA_HOURLY["intensity"]] = InterPhour[
        missing_intensity_mask, DATA_HOURLY["accum"]
    ]

    if currentHourOffset is None:
        currentHourOffset = baseTimeOffset

    dayZeroPrepRain = InterPhour[:, DATA_HOURLY["rain"]].copy()
    dayZeroPrepRain[hourlyDayIndex != 0] = 0
    if not timeMachine:
        dayZeroPrepRain[int(currentHourOffset) :] = 0

    dayZeroPrepSnow = InterPhour[:, DATA_HOURLY["snow"]].copy()
    dayZeroPrepSnow[hourlyDayIndex != 0] = 0
    if not timeMachine:
        dayZeroPrepSnow[int(currentHourOffset) :] = 0

    dayZeroPrepSleet = InterPhour[:, DATA_HOURLY["ice"]].copy()
    dayZeroPrepSleet[hourlyDayIndex != 0] = 0
    if not timeMachine:
        dayZeroPrepSleet[int(currentHourOffset) :] = 0

    dayZeroRain = dayZeroPrepRain.sum()
    dayZeroSnow = dayZeroPrepSnow.sum()
    dayZeroIce = dayZeroPrepSleet.sum()

    if not timeMachine:
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["intensity"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["accum"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["rain"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["snow"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["ice"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["mixed_freezing_rain"]] = 0
        InterPhour[0 : int(baseTimeOffset), DATA_HOURLY["prob"]] = 0

    InterPhour[:, DATA_HOURLY["rain_intensity"]] = 0
    InterPhour[:, DATA_HOURLY["snow_intensity"]] = 0
    InterPhour[:, DATA_HOURLY["ice_intensity"]] = 0

    rain_mask = InterPhour[:, DATA_HOURLY["type"]] == PRECIP_IDX["rain"]
    InterPhour[rain_mask, DATA_HOURLY["rain_intensity"]] = InterPhour[
        rain_mask, DATA_HOURLY["intensity"]
    ]

    snow_mask = InterPhour[:, DATA_HOURLY["type"]] == PRECIP_IDX["snow"]
    InterPhour[snow_mask, DATA_HOURLY["snow_intensity"]] = (
        InterPhour[snow_mask, DATA_HOURLY["intensity"]] * 10
    )

    sleet_mask = np.isin(
        InterPhour[:, DATA_HOURLY["type"]],
        (PRECIP_IDX["ice"], PRECIP_IDX["sleet"], PRECIP_IDX["mixed"]),
    )
    InterPhour[sleet_mask, DATA_HOURLY["ice_intensity"]] = InterPhour[
        sleet_mask, DATA_HOURLY["intensity"]
    ]

    # Mixed GEPS/REPS hours share their intensity like their accumulation; snow
    # intensity is liquid x 10 as above
    if mixed_rows.size > 0:
        mixed_intensity = InterPhour[mixed_rows, DATA_HOURLY["intensity"]]
        InterPhour[mixed_rows, DATA_HOURLY["rain_intensity"]] = (
            mixed_intensity * mixed_shares["rain"]
        )
        InterPhour[mixed_rows, DATA_HOURLY["snow_intensity"]] = (
            mixed_intensity * mixed_shares["snow"] * 10
        )
        InterPhour[mixed_rows, DATA_HOURLY["ice_intensity"]] = (
            mixed_intensity * mixed_shares["ice"]
        )

    return dayZeroRain, dayZeroSnow, dayZeroIce


def _build_hourly_display(
    hour_array,
    InterPhour,
    tempUnits,
    windUnit,
    visUnits,
    prepIntensityUnit,
    prepAccumUnit,
    station_pressure_inputs,
):
    """
    Build hourly display data.

    Args:
        hour_array: Hour array.
        InterPhour: Hourly interpolated data.
        tempUnits: Temperature unit.
        windUnit: Wind speed unit.
        visUnits: Visibility unit.
        prepIntensityUnit: Precipitation intensity unit.
        prepAccumUnit: Precipitation accumulation unit.
        station_pressure_inputs: Station pressure inputs.

    Returns:
        Hourly display data array.
    """
    hourly_display = np.zeros((len(hour_array), max(DATA_HOURLY.values()) + 1))

    if tempUnits == 0:
        hourly_display[:, DATA_HOURLY["temp"]] = (
            InterPhour[:, DATA_HOURLY["temp"]] * 9 / 5 + 32
        )
        hourly_display[:, DATA_HOURLY["apparent"]] = (
            InterPhour[:, DATA_HOURLY["apparent"]] * 9 / 5 + 32
        )
        hourly_display[:, DATA_HOURLY["dew"]] = (
            InterPhour[:, DATA_HOURLY["dew"]] * 9 / 5 + 32
        )
        hourly_display[:, DATA_HOURLY["feels_like"]] = (
            InterPhour[:, DATA_HOURLY["feels_like"]] * 9 / 5 + 32
        )
    else:
        hourly_display[:, DATA_HOURLY["temp"]] = InterPhour[:, DATA_HOURLY["temp"]]
        hourly_display[:, DATA_HOURLY["apparent"]] = InterPhour[
            :, DATA_HOURLY["apparent"]
        ]
        hourly_display[:, DATA_HOURLY["dew"]] = InterPhour[:, DATA_HOURLY["dew"]]
        hourly_display[:, DATA_HOURLY["feels_like"]] = InterPhour[
            :, DATA_HOURLY["feels_like"]
        ]

    hourly_display[:, DATA_HOURLY["wind"]] = (
        InterPhour[:, DATA_HOURLY["wind"]] * windUnit
    )
    hourly_display[:, DATA_HOURLY["gust"]] = (
        InterPhour[:, DATA_HOURLY["gust"]] * windUnit
    )
    hourly_display[:, DATA_HOURLY["vis"]] = InterPhour[:, DATA_HOURLY["vis"]] * visUnits
    hourly_display[:, DATA_HOURLY["intensity"]] = (
        InterPhour[:, DATA_HOURLY["intensity"]] * prepIntensityUnit
    )
    hourly_display[:, DATA_HOURLY["error"]] = (
        InterPhour[:, DATA_HOURLY["error"]] * prepIntensityUnit
    )
    hourly_display[:, DATA_HOURLY["rain"]] = (
        InterPhour[:, DATA_HOURLY["rain"]] * prepAccumUnit
    )
    hourly_display[:, DATA_HOURLY["snow"]] = (
        InterPhour[:, DATA_HOURLY["snow"]] * prepAccumUnit
    )
    hourly_display[:, DATA_HOURLY["ice"]] = (
        InterPhour[:, DATA_HOURLY["ice"]] * prepAccumUnit
    )
    hourly_display[:, DATA_HOURLY["rain_intensity"]] = (
        InterPhour[:, DATA_HOURLY["rain_intensity"]] * prepIntensityUnit
    )
    hourly_display[:, DATA_HOURLY["snow_intensity"]] = (
        InterPhour[:, DATA_HOURLY["snow_intensity"]] * prepIntensityUnit
    )
    hourly_display[:, DATA_HOURLY["ice_intensity"]] = (
        InterPhour[:, DATA_HOURLY["ice_intensity"]] * prepIntensityUnit
    )
    hourly_display[:, DATA_HOURLY["pressure"]] = (
        InterPhour[:, DATA_HOURLY["pressure"]] / 100
    )
    hourly_display[:, DATA_HOURLY["storm_dist"]] = (
        InterPhour[:, DATA_HOURLY["storm_dist"]] * visUnits
    )
    hourly_display[:, DATA_HOURLY["prob"]] = InterPhour[:, DATA_HOURLY["prob"]]
    hourly_display[:, DATA_HOURLY["humidity"]] = InterPhour[:, DATA_HOURLY["humidity"]]
    hourly_display[:, DATA_HOURLY["bearing"]] = InterPhour[:, DATA_HOURLY["bearing"]]
    hourly_display[:, DATA_HOURLY["cloud"]] = InterPhour[:, DATA_HOURLY["cloud"]]
    hourly_display[:, DATA_HOURLY["uv"]] = InterPhour[:, DATA_HOURLY["uv"]]
    hourly_display[:, DATA_HOURLY["ozone"]] = InterPhour[:, DATA_HOURLY["ozone"]]
    hourly_display[:, DATA_HOURLY["smoke"]] = InterPhour[:, DATA_HOURLY["smoke"]]
    hourly_display[:, DATA_HOURLY["storm_dir"]] = InterPhour[
        :, DATA_HOURLY["storm_dir"]
    ]
    hourly_display[:, DATA_HOURLY["fire"]] = InterPhour[:, DATA_HOURLY["fire"]]
    hourly_display[:, DATA_HOURLY["solar"]] = InterPhour[:, DATA_HOURLY["solar"]]
    hourly_display[:, DATA_HOURLY["cape"]] = InterPhour[:, DATA_HOURLY["cape"]]
    if station_pressure_inputs is not None:
        hourly_display[:, DATA_HOURLY["station_pressure"]] = (
            InterPhour[:, DATA_HOURLY["station_pressure"]] / 100
        )
    hourly_display[:, DATA_HOURLY["lifted_index"]] = InterPhour[
        :, DATA_HOURLY["lifted_index"]
    ]
    hourly_display[:, DATA_HOURLY["vertical_velocity"]] = InterPhour[
        :, DATA_HOURLY["vertical_velocity"]
    ]
    hourly_display[:, DATA_HOURLY["convective_inhibition"]] = InterPhour[
        :, DATA_HOURLY["convective_inhibition"]
    ]
    hourly_display[:, DATA_HOURLY["k_index"]] = InterPhour[:, DATA_HOURLY["k_index"]]

    hourly_rounding_map = {
        DATA_HOURLY["temp"]: ROUNDING_RULES.get("temperature", 2),
        DATA_HOURLY["apparent"]: ROUNDING_RULES.get("apparentTemperature", 2),
        DATA_HOURLY["dew"]: ROUNDING_RULES.get("dewPoint", 2),
        DATA_HOURLY["feels_like"]: ROUNDING_RULES.get("feelsLike", 2),
        DATA_HOURLY["wind"]: ROUNDING_RULES.get("windSpeed", 2),
        DATA_HOURLY["gust"]: ROUNDING_RULES.get("windGust", 2),
        DATA_HOURLY["vis"]: ROUNDING_RULES.get("visibility", 2),
        DATA_HOURLY["intensity"]: ROUNDING_RULES.get("precipIntensity", 4),
        DATA_HOURLY["error"]: ROUNDING_RULES.get("precipIntensityError", 4),
        DATA_HOURLY["rain"]: ROUNDING_RULES.get("liquidAccumulation", 2),
        DATA_HOURLY["snow"]: ROUNDING_RULES.get("snowAccumulation", 2),
        DATA_HOURLY["ice"]: ROUNDING_RULES.get("iceAccumulation", 2),
        DATA_HOURLY["rain_intensity"]: ROUNDING_RULES.get("rainIntensity", 4),
        DATA_HOURLY["snow_intensity"]: ROUNDING_RULES.get("snowIntensity", 4),
        DATA_HOURLY["ice_intensity"]: ROUNDING_RULES.get("iceIntensity", 4),
        DATA_HOURLY["pressure"]: ROUNDING_RULES.get("pressure", 2),
        DATA_HOURLY["storm_dist"]: ROUNDING_RULES.get("nearestStormDistance", 2),
        DATA_HOURLY["prob"]: ROUNDING_RULES.get("precipProbability", 2),
        DATA_HOURLY["humidity"]: ROUNDING_RULES.get("humidity", 2),
        DATA_HOURLY["cloud"]: ROUNDING_RULES.get("cloudCover", 2),
        DATA_HOURLY["uv"]: ROUNDING_RULES.get("uvIndex", 2),
        DATA_HOURLY["ozone"]: ROUNDING_RULES.get("ozone", 2),
        DATA_HOURLY["smoke"]: ROUNDING_RULES.get("smoke", 2),
        DATA_HOURLY["fire"]: ROUNDING_RULES.get("fireIndex", 2),
        DATA_HOURLY["solar"]: ROUNDING_RULES.get("solar", 2),
        DATA_HOURLY["cape"]: ROUNDING_RULES.get("cape", 0),
        DATA_HOURLY["bearing"]: ROUNDING_RULES.get("windBearing", 0),
        DATA_HOURLY["lifted_index"]: ROUNDING_RULES.get("liftedIndex", 0),
        DATA_HOURLY["vertical_velocity"]: ROUNDING_RULES.get("verticalVelocity", 2),
        DATA_HOURLY["convective_inhibition"]: ROUNDING_RULES.get(
            "convectiveInhibition", 0
        ),
        DATA_HOURLY["k_index"]: ROUNDING_RULES.get("kIndex", 0),
        DATA_HOURLY["station_pressure"]: ROUNDING_RULES.get("stationPressure", 0),
    }

    # One np.round call per distinct number of decimals
    columns_by_decimals = {}
    for column, decimals in hourly_rounding_map.items():
        columns_by_decimals.setdefault(decimals, []).append(column)
    for decimals, columns in columns_by_decimals.items():
        hourly_display[:, columns] = np.round(hourly_display[:, columns], decimals)

    return hourly_display


def build_hourly_block(
    *,
    source_list,
    InterPhour: np.ndarray,
    hour_array_grib: np.ndarray,
    hour_array: np.ndarray,
    InterSday: np.ndarray,
    hourlyDayIndex: np.ndarray,
    baseTimeOffset: float,
    timeMachine: bool,
    tmExtra: bool,
    prepIntensityUnit: float,
    prepAccumUnit: float,
    windUnit: float,
    visUnits: float,
    tempUnits: int,
    humidUnit: float,
    extraVars,
    summaryText: bool,
    icon: str,
    translation,
    unitSystem: str,
    aqiSystem: str | None = None,
    is_all_night: bool = False,
    tz_name,
    InterThour_inputs,
    prcipIntensity_inputs,
    prcipProbability_inputs,
    prcipType_inputs,
    temperature_inputs,
    dew_inputs,
    humidity_inputs,
    pressure_inputs,
    wind_inputs,
    gust_inputs,
    bearing_inputs,
    cloud_inputs,
    uv_inputs,
    vis_inputs,
    ozone_inputs,
    smoke_inputs,
    accum_inputs,
    nearstorm_inputs,
    station_pressure_inputs,
    era5_rain_intensity,
    era5_snow_water_equivalent,
    fire_inputs,
    feels_like_inputs,
    solar_inputs,
    cape_inputs,
    error_inputs,
    lifted_index_inputs,
    vertical_velocity_inputs,
    convective_inhibition_inputs,
    k_index_inputs,
    version,
    aq_inputs=None,
    inc_airqualitydetails: int = 0,
    minute_presence: dict | None = None,
    urma_hour_mask: np.ndarray | None = None,
    display_hours: range | None = None,
    currentHourOffset: float | None = None,
    input_sources: dict | None = None,
    used_hours: np.ndarray | None = None,
    ensemble_precip_rates: np.ndarray | None = None,
):
    """
    Build hourly output objects and summary text/icon lists.

    This function coordinates the calculation of hourly weather data,
    including precipitation chances, intensity, input variable processing,
    derived metrics, and final display object construction.

    Args:
        source_list: List of data sources.
        InterPhour: Hourly interpolated data.
        hour_array_grib: GRIB hour array.
        hour_array: Hour array.
        InterSday: Daily source data.
        hourlyDayIndex: Hourly day index.
        baseTimeOffset: Base time offset.
        timeMachine: Whether this is a time machine request.
        tmExtra: Extra time machine parameters.
        prepIntensityUnit: Precipitation intensity unit.
        prepAccumUnit: Precipitation accumulation unit.
        windUnit: Wind speed unit.
        visUnits: Visibility unit.
        tempUnits: Temperature unit.
        humidUnit: Humidity unit.
        extraVars: Extra variables.
        summaryText: Whether to generate summary text.
        icon: Icon set.
        translation: Translation function.
        unitSystem: Unit system.
        is_all_night: Whether the forecast is for all night.
        tz_name: Timezone name.
        InterThour_inputs: Inputs for hourly interpolation.
        prcipIntensity_inputs: Precipitation intensity inputs.
        prcipProbability_inputs: Precipitation probability inputs.
        temperature_inputs: Temperature inputs.
        dew_inputs: Dew point inputs.
        humidity_inputs: Humidity inputs.
        pressure_inputs: Pressure inputs.
        wind_inputs: Wind speed inputs.
        gust_inputs: Wind gust inputs.
        bearing_inputs: Wind bearing inputs.
        cloud_inputs: Cloud cover inputs.
        uv_inputs: UV index inputs.
        vis_inputs: Visibility inputs.
        ozone_inputs: Ozone inputs.
        smoke_inputs: Smoke inputs.
        accum_inputs: Accumulation inputs.
        nearstorm_inputs: Near storm inputs.
        station_pressure_inputs: Station pressure inputs.
        era5_rain_intensity: ERA5 rain intensity.
        era5_snow_water_equivalent: ERA5 snow water equivalent.
        fire_inputs: Fire index inputs.
        feels_like_inputs: Feels like temperature inputs.
        solar_inputs: Solar inputs.
        cape_inputs: CAPE inputs.
        error_inputs: Error inputs.
        version: API version.
        display_hours: Hours (indices) to build response objects for; None
            builds all. See ``build_hourly_objects``.
        currentHourOffset: Hour row of the requested time when it differs from
            baseTimeOffset (a future day); see ``_calculate_derived_metrics``.
        input_sources: Each input stack's column sources, from
            ``prepare_data_inputs``.
        used_hours: (hours, USED_SOURCE_KEYS) bool mask; each hour's selected
            source is marked in it for flags.sources. None (version 1, or no
            flags) skips that.
        ensemble_precip_rates: GEPS/REPS type mean rates of the hours they
            supplied, which split their mixed hours (``prepare_data_inputs``).

    Returns:
        Tuple containing hourly lists and arrays.
    """

    if input_sources is None:
        input_sources = {}

    _calculate_intensity_prob(
        hour_array_grib,
        InterPhour,
        prcipType_inputs,
        prcipIntensity_inputs,
        prcipProbability_inputs,
        input_sources,
        used_hours,
    )

    _process_input_vars(
        InterPhour,
        error_inputs,
        temperature_inputs,
        dew_inputs,
        humidity_inputs,
        pressure_inputs,
        wind_inputs,
        gust_inputs,
        bearing_inputs,
        cloud_inputs,
        uv_inputs,
        vis_inputs,
        ozone_inputs,
        smoke_inputs,
        accum_inputs,
        nearstorm_inputs,
        fire_inputs,
        solar_inputs,
        cape_inputs,
        feels_like_inputs,
        station_pressure_inputs,
        humidUnit,
        lifted_index_inputs,
        vertical_velocity_inputs,
        convective_inhibition_inputs,
        k_index_inputs,
        input_sources,
        used_hours,
    )

    # Populate AQ columns from aq_inputs. Only version 2 responses return these
    # columns or the AQI, which costs about 0.8 ms per request here.
    if aq_inputs is not None and version >= 2:
        try:
            num_rows = InterPhour.shape[0]

            def _fill_aq_col(col_key, src_key, clip_min, clip_max):
                vals = aq_inputs.get(src_key)
                if vals is not None:
                    arr = np.asarray(vals, dtype=float)
                    n = min(len(arr), num_rows)
                    InterPhour[:n, DATA_HOURLY[col_key]] = np.clip(
                        arr[:n], clip_min, clip_max
                    )

            _fill_aq_col("pm25", "pm25", CLIP_PM25["min"], CLIP_PM25["max"])
            _fill_aq_col("pm10", "pm10", CLIP_PM10["min"], CLIP_PM10["max"])
            _fill_aq_col("o3", "o3", CLIP_O3_PPB["min"], CLIP_O3_PPB["max"])
            _fill_aq_col("no2", "no2", CLIP_NO2_PPB["min"], CLIP_NO2_PPB["max"])
            _fill_aq_col("so2", "so2", CLIP_SO2_PPB["min"], CLIP_SO2_PPB["max"])
            _fill_aq_col("co", "co", CLIP_CO_PPB["min"], CLIP_CO_PPB["max"])

            # Compute AQI from pollutant concentrations
            aqi_series = {
                pollutant: InterPhour[:, DATA_HOURLY[pollutant]]
                for pollutant in ("pm25", "pm10", "o3", "no2", "so2", "co")
            }
            aqi_arr = compute_aqi_with_lead_in(
                aqiSystem if aqiSystem is not None else unitSystem,
                aq_inputs.get("lead_in"),
                **aqi_series,
            )
            # The current section reuses this when its concentrations match.
            aq_inputs["hourly_aqi"] = (aqi_arr, aqi_series)
            # Israel AQI has a scale of -400 to 100, so we need to clip it differently than the standard AQI scale of 0-500.
            if aqiSystem == "il":
                InterPhour[:, DATA_HOURLY["aqi"]] = np.clip(
                    aqi_arr, CLIP_IL_AQI["min"], CLIP_IL_AQI["max"]
                )
            else:
                InterPhour[:, DATA_HOURLY["aqi"]] = np.clip(
                    aqi_arr, CLIP_AQI["min"], CLIP_AQI["max"]
                )
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            # Current AQI computation is non-fatal; log for observability
            logger.debug("Current AQI computation failed: %s", exc)

    dayZeroRain, dayZeroSnow, dayZeroIce = _calculate_derived_metrics(
        InterPhour,
        hourlyDayIndex,
        baseTimeOffset,
        timeMachine,
        urma_hour_mask,
        currentHourOffset,
        ensemble_precip_rates,
    )

    # Mark hours as mixed when all component types are present for that hour.
    # Use accumulation thresholds to avoid noise-driven mixed flags.
    try:
        accum_thresh = PRECIP_ACCUM_NOISE_THRESHOLD
        mixed_mask = (
            (InterPhour[:, DATA_HOURLY["rain"]] > accum_thresh)
            & (InterPhour[:, DATA_HOURLY["snow"]] > accum_thresh)
            & (InterPhour[:, DATA_HOURLY["ice"]] > accum_thresh)
        )
        InterPhour[mixed_mask, DATA_HOURLY["type"]] = PRECIP_IDX["mixed"]
    except (IndexError, TypeError, ValueError):
        # Safe no-op on any unexpected shapes/types
        pass

    # If minute-level presence flags are provided for the current hour, prefer
    # minute-derived detection for that hour (more accurate for short bursts).
    if minute_presence is not None:
        try:
            idx = int(
                baseTimeOffset if currentHourOffset is None else currentHourOffset
            )
            if (
                0 <= idx < InterPhour.shape[0]
                and minute_presence.get("has_rain", False)
                and minute_presence.get("has_snow", False)
                and minute_presence.get("has_ice", False)
            ):
                InterPhour[idx, DATA_HOURLY["type"]] = PRECIP_IDX["mixed"]
        except (ValueError, IndexError):
            pass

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
    PTypeHour = pTypeMap[
        np.nan_to_num(InterPhour[:, DATA_HOURLY["type"]], 0).astype(int)
    ]
    PTextHour = pTextMap[
        np.nan_to_num(InterPhour[:, DATA_HOURLY["type"]], 0).astype(int)
    ]

    # Global zeroing
    InterPhour[((InterPhour >= -0.01) & (InterPhour <= 0.01))] = 0

    # Only the response objects read the display values
    hourly_display = None
    if display_hours is None or len(display_hours) > 0:
        hourly_display = _build_hourly_display(
            hour_array,
            InterPhour,
            tempUnits,
            windUnit,
            visUnits,
            prepIntensityUnit,
            prepAccumUnit,
            station_pressure_inputs,
        )

    (
        hourList,
        hourList_si,
        hourIconList,
        hourTextList,
    ) = build_hourly_objects(
        hour_array_grib=hour_array_grib,
        InterSday=InterSday,
        hourlyDayIndex=hourlyDayIndex,
        InterPhour=InterPhour,
        hourly_display=hourly_display,
        PTypeHour=PTypeHour,
        PTextHour=PTextHour,
        summaryText=summaryText,
        icon=icon,
        translation=translation,
        tempUnits=tempUnits,
        timeMachine=timeMachine,
        tmExtra=tmExtra,
        extraVars=extraVars,
        version=version,
        inc_airqualitydetails=inc_airqualitydetails,
        display_hours=display_hours,
    )

    return (
        hourList,
        hourList_si,
        hourIconList,
        hourTextList,
        dayZeroRain,
        dayZeroSnow,
        dayZeroIce,
        hourly_display,
        PTypeHour,
        PTextHour,
        InterPhour,
    )


# The per-hour objects, in response order: (key, InterPhour column). Reading ~60
# values through itemgetter and dict(zip) is cheaper than a dict literal that
# indexes each one. Keys that aren't a plain column read (time,
# summary, icon, precipType, precipAccumulation) are placeholders here, set in
# build_hourly_objects, so that the key order stays the response's.
_HOUR_SI_FIELDS = (
    ("time", DATA_HOURLY["time"]),
    ("temperature", DATA_HOURLY["temp"]),
    ("dewPoint", DATA_HOURLY["dew"]),
    ("humidity", DATA_HOURLY["humidity"]),
    ("windSpeed", DATA_HOURLY["wind"]),
    ("visibility", DATA_HOURLY["vis"]),
    ("cloudCover", DATA_HOURLY["cloud"]),
    ("smoke", DATA_HOURLY["smoke"]),
    ("precipType", DATA_HOURLY["type"]),
    ("precipProbability", DATA_HOURLY["prob"]),
    ("cape", DATA_HOURLY["cape"]),
    ("liquidAccumulation", DATA_HOURLY["rain"]),
    ("snowAccumulation", DATA_HOURLY["snow"]),
    ("iceAccumulation", DATA_HOURLY["ice"]),
    ("rainIntensity", DATA_HOURLY["rain_intensity"]),
    ("snowIntensity", DATA_HOURLY["snow_intensity"]),
    ("iceIntensity", DATA_HOURLY["ice_intensity"]),
    ("precipIntensity", DATA_HOURLY["intensity"]),
    ("precipIntensityError", DATA_HOURLY["error"]),
    ("liftedIndex", DATA_HOURLY["lifted_index"]),
    ("verticalVelocity", DATA_HOURLY["vertical_velocity"]),
    ("convectiveInhibition", DATA_HOURLY["convective_inhibition"]),
    ("kIndex", DATA_HOURLY["k_index"]),
)
_HOUR_DISPLAY_FIELDS = (
    ("time", DATA_HOURLY["time"]),
    ("summary", DATA_HOURLY["time"]),
    ("icon", DATA_HOURLY["time"]),
    ("precipIntensity", DATA_HOURLY["intensity"]),
    ("precipProbability", DATA_HOURLY["prob"]),
    ("precipIntensityError", DATA_HOURLY["error"]),
    ("precipAccumulation", DATA_HOURLY["rain"]),
    ("precipType", DATA_HOURLY["type"]),
    ("rainIntensity", DATA_HOURLY["rain_intensity"]),
    ("snowIntensity", DATA_HOURLY["snow_intensity"]),
    ("iceIntensity", DATA_HOURLY["ice_intensity"]),
    ("temperature", DATA_HOURLY["temp"]),
    ("apparentTemperature", DATA_HOURLY["apparent"]),
    ("dewPoint", DATA_HOURLY["dew"]),
    ("humidity", DATA_HOURLY["humidity"]),
    ("pressure", DATA_HOURLY["pressure"]),
    ("windSpeed", DATA_HOURLY["wind"]),
    ("windGust", DATA_HOURLY["gust"]),
    ("windBearing", DATA_HOURLY["bearing"]),
    ("cloudCover", DATA_HOURLY["cloud"]),
    ("uvIndex", DATA_HOURLY["uv"]),
    ("visibility", DATA_HOURLY["vis"]),
    ("ozone", DATA_HOURLY["ozone"]),
    ("smoke", DATA_HOURLY["smoke"]),
    ("liquidAccumulation", DATA_HOURLY["rain"]),
    ("snowAccumulation", DATA_HOURLY["snow"]),
    ("iceAccumulation", DATA_HOURLY["ice"]),
    ("nearestStormDistance", DATA_HOURLY["storm_dist"]),
    ("nearestStormBearing", DATA_HOURLY["storm_dir"]),
    ("fireIndex", DATA_HOURLY["fire"]),
    ("feelsLike", DATA_HOURLY["feels_like"]),
    ("solar", DATA_HOURLY["solar"]),
    ("cape", DATA_HOURLY["cape"]),
    ("liftedIndex", DATA_HOURLY["lifted_index"]),
    ("verticalVelocity", DATA_HOURLY["vertical_velocity"]),
    ("convectiveInhibition", DATA_HOURLY["convective_inhibition"]),
    ("kIndex", DATA_HOURLY["k_index"]),
)
# Display fields returned as whole numbers
_HOUR_DISPLAY_INT_FIELDS = (
    ("windBearing", DATA_HOURLY["bearing"]),
    ("nearestStormBearing", DATA_HOURLY["storm_dir"]),
    ("cape", DATA_HOURLY["cape"]),
    ("liftedIndex", DATA_HOURLY["lifted_index"]),
    ("convectiveInhibition", DATA_HOURLY["convective_inhibition"]),
    ("kIndex", DATA_HOURLY["k_index"]),
)
_HOUR_SI_KEYS = tuple(key for key, _ in _HOUR_SI_FIELDS)
_hour_si_values = itemgetter(*(column for _, column in _HOUR_SI_FIELDS))
_HOUR_DISPLAY_KEYS = tuple(key for key, _ in _HOUR_DISPLAY_FIELDS)
_hour_display_values = itemgetter(*(column for _, column in _HOUR_DISPLAY_FIELDS))


def build_hourly_objects(
    *,
    hour_array_grib: np.ndarray,
    InterSday: np.ndarray,
    hourlyDayIndex: np.ndarray,
    InterPhour: np.ndarray,
    hourly_display: np.ndarray,
    PTypeHour: np.ndarray,
    PTextHour: np.ndarray,
    summaryText: bool,
    icon: str,
    translation,
    tempUnits: int,
    timeMachine: bool,
    tmExtra: bool,
    extraVars,
    version,
    inc_airqualitydetails: int = 0,
    display_hours: range | None = None,
):
    """
    Create hourly response objects and associated summary/icon lists.

    Args:
        hour_array_grib: GRIB hour array.
        InterSday: Daily source data.
        hourlyDayIndex: Hourly day index.
        InterPhour: Hourly interpolated data.
        hourly_display: Hourly display data.
        PTypeHour: Precipitation type for each hour.
        PTextHour: Precipitation text for each hour.
        summaryText: Whether to generate summary text.
        icon: Icon set.
        translation: Translation function.
        tempUnits: Temperature unit.
        timeMachine: Whether this is a time machine request.
        tmExtra: Extra time machine parameters.
        extraVars: Extra variables.
        version: API version.
        display_hours: Hours (indices) whose response objects, SI objects, text
            and icon are built; None builds every hour.

    Returns:
        Tuple containing hour lists and icon/text lists. hourList and hourList_si
        hold None for hours outside ``display_hours``; the icon/text lists hold
        only the hours that were built.
    """
    n_hours = len(hour_array_grib)
    built_hours = (
        range(n_hours)
        if display_hours is None
        else range(max(display_hours.start, 0), min(display_hours.stop, n_hours))
    )
    hourList = [None] * n_hours
    hourList_si = [None] * n_hours
    hourIconList = []
    hourTextList = []
    if not built_hours:
        return hourList, hourList_si, hourIconList, hourTextList

    # Convert the returned rows to Python lists once: indexing 2-D arrays element
    # by element (~70 scalars per hour) used to dominate this function. The values
    # are the same, as Python floats rather than numpy scalars. The response
    # objects, their text and icon are only built for the hours that are returned;
    # the daily text reads the hourly matrix through HourColumns.
    start, stop = built_hours.start, built_hours.stop
    hour_times = hour_array_grib[start:stop].tolist()
    si_rows = InterPhour[start:stop].tolist()
    display_rows = hourly_display[start:stop].tolist()
    day_of_hour = hourlyDayIndex[start:stop]
    sunrise_by_hour = InterSday[day_of_hour, DATA_DAY["sunrise"]].tolist()
    sunset_by_hour = InterSday[day_of_hour, DATA_DAY["sunset"]].tolist()
    precip_types = PTypeHour[start:stop].tolist()
    if version >= 2 and inc_airqualitydetails:
        # numpy rounding (not Python's round) to match the previous output
        aq_rounded = {
            key: np.round(InterPhour[start:stop, DATA_HOURLY[key]], 1).tolist()
            for key in ("pm25", "pm10", "o3", "no2", "so2", "co")
        }

    for row, idx in enumerate(built_hours):
        hour_time = hour_times[row]
        si = si_rows[row]
        disp = display_rows[row]
        isDay = sunrise_by_hour[row] <= hour_time <= sunset_by_hour[row]
        hour_time_int = int(hour_time) if not math.isnan(hour_time) else 0

        hourItem_si = dict(zip(_HOUR_SI_KEYS, _hour_si_values(si)))
        hourItem_si["time"] = hour_time_int
        hourItem_si["precipType"] = precip_types[row]
        hourList_si[idx] = hourItem_si

        if summaryText:
            hourText, hourIcon = calculate_text(hourItem_si, isDay, "hour", icon)
            hourText = translation.translate(["title", hourText])
        else:
            hourText, hourIcon = apply_legacy_hourly_text(
                hour_item_si=hourItem_si,
                is_day=isDay,
            )

        hourItem = dict(zip(_HOUR_DISPLAY_KEYS, _hour_display_values(disp)))
        hourItem["time"] = hour_time_int
        hourItem["summary"] = hourText
        hourItem["icon"] = hourIcon
        hourItem["precipAccumulation"] = (
            disp[DATA_HOURLY["rain"]]
            + disp[DATA_HOURLY["snow"]]
            + disp[DATA_HOURLY["ice"]]
        )
        hourItem["precipType"] = precip_types[row]
        for key, column in _HOUR_DISPLAY_INT_FIELDS:
            hourItem[key] = _safe_int(disp[column])

        if "stationPressure" in extraVars:
            hourItem["stationPressure"] = disp[DATA_HOURLY["station_pressure"]]

        if version >= 2:
            # AQI is always included for v2+; detail pollutants gated on inc_airqualitydetails
            aqi_val = si[DATA_HOURLY["aqi"]]
            hourItem["airQualityIndex"] = (
                round(aqi_val) if not math.isnan(aqi_val) else np.nan
            )
            if inc_airqualitydetails:
                hourItem["pm25"] = aq_rounded["pm25"][row]
                hourItem["pm10"] = aq_rounded["pm10"][row]
                hourItem["ozoneConcentration"] = aq_rounded["o3"][row]
                hourItem["no2Concentration"] = aq_rounded["no2"][row]
                hourItem["so2Concentration"] = aq_rounded["so2"][row]
                hourItem["coConcentration"] = aq_rounded["co"][row]

        if version < 2:
            # Before version 2, apparentTemperature and feelsLike were the same
            hourItem["apparentTemperature"] = hourItem["feelsLike"]

        if timeMachine and not tmExtra:
            hourItem.pop("uvIndex", None)
            hourItem.pop("ozone", None)

        hourList[idx] = hourItem
        hourIconList.append(hourIcon)
        hourTextList.append(hourItem["summary"])

    return hourList, hourList_si, hourIconList, hourTextList
