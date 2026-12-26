# %% Script to contain the shared decisions behind the text summaries of the
# forecast data for Pirate Weather that need more than a limit. Each is made here once,
# whichever summary (now, hour, next hour, half-day, day, next 24 hours or week) needs it:
#
#   what falls and how hard      calculate_precip_text, dominant_precip_type
#   thunderstorms                calculate_thunderstorm_text
#   snow depth                   estimate_snow_height
#
# The words, their limits, icons and importance are in PirateConditions.
import math
from bisect import bisect_right
from collections import Counter

import numpy as np

from API.constants.api_const import PRECIP_TYPES
from API.constants.shared_const import KELVIN_TO_CELSIUS
from API.constants.text_const import (
    CAPE_THRESHOLDS,
    CIN_THRESHOLDS,
    DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    DEWPOINT_DEPRESSION_FOR_STORM,
    HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    KI_THRESHOLDS,
    LI_THRESHOLDS,
    LIQUID_DENSITY_CONVERSION,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    SNOW_DENSITY_CONST,
    SNOW_INTENSITY_THRESHOLDS,
    SNOW_TO_LIQUID_RATIO,
    THUNDERSTORM_DRY_AIR_REDUCTION,
    THUNDERSTORM_FULL_POP,
    THUNDERSTORM_MIN_POINTS,
    THUNDERSTORM_MIN_POP_SHARE,
    THUNDERSTORM_MODERATE_CAP_REDUCTION,
    THUNDERSTORM_POINTS,
    THUNDERSTORM_SCORE,
    THUNDERSTORM_STRONG_CAP_SHARE,
    VV_THRESHOLDS,
)
from API.PirateConditions import PRECIP_TEXTS, icon_of

# The rates at which precipitation becomes light, plain and heavy (mm/h)
LIQUID_LIMITS = tuple(
    PRECIP_INTENSITY_THRESHOLDS[level] for level in ("light", "mid", "heavy")
)
SNOW_LIMITS = tuple(
    SNOW_INTENSITY_THRESHOLDS[level] for level in ("light", "mid", "heavy")
)

# For each stability index: its points, the value that gives none and the value that gives
# all of them. The score is normalised by the points of the indices actually available.
THUNDERSTORM_INDICES = (
    (THUNDERSTORM_POINTS["cape"], CAPE_THRESHOLDS["low"], CAPE_THRESHOLDS["high"]),
    (THUNDERSTORM_POINTS["lifted_index"], LI_THRESHOLDS["low"], LI_THRESHOLDS["high"]),
    (THUNDERSTORM_POINTS["k_index"], KI_THRESHOLDS["low"], KI_THRESHOLDS["high"]),
    # Upward motion is negative
    (THUNDERSTORM_POINTS["vertical_velocity"], 0, -VV_THRESHOLDS["strong_upward"]),
)
# A lower chance of precipitation than "high" makes thunderstorms less likely
THUNDERSTORM_POP = {"low": PRECIP_PROB_THRESHOLD, "high": THUNDERSTORM_FULL_POP}

KNOWN_PRECIP_TYPES = tuple(
    PRECIP_TYPES[kind] for kind in ("rain", "snow", "sleet", "ice", "mixed", "none")
)


def most_common(lst):
    """
    Finds the most common icon to use as the icon

    Parameters:
    - lst (arr): An array of weekly icons

    Returns:
    - str: The most common icon in the lst.
    """
    data = Counter(lst)
    return data.most_common(1)[0][0]


def fill_missing(value, default):
    """``value``, or ``default`` where it is missing (NaN). For one hour or an array."""
    if isinstance(value, np.ndarray):
        return np.where(np.isnan(value), default, value)
    return default if math.isnan(value) else value


def calculate_precip_text(
    precipType,
    type,
    rainAccum,
    snowAccum,
    sleetAccum,
    pop=1,
    icon="darksky",
    isDayTime=True,
    # Type-specific peak or instant intensities (mm/h)
    eff_rain_intensity=0,
    eff_snow_intensity=0,
    eff_ice_intensity=0,
):
    """
    Calculates the precipitation text and icon.
    All inputs are expected in SI units (mm/h for intensity, mm for accumulation).

    Parameters:
    - precipType (str): The type of precipitation
    - type (str): What type of summary is being generated. "week" uses the daily
      accumulation thresholds, any other the hourly ones.
    - rainAccum (float): The rain accumulation during a period in mm
    - snowAccum (float): The snow accumulation during a period in mm
    - sleetAccum (float): The ice/sleet accumulation during a period in mm
    - pop (float): The current probability of precipitation defaulting to 1
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather
    - isDayTime (bool): Whether its currently day or night
    - eff_rain_intensity (float): The effective rain intensity in mm/h
    - eff_snow_intensity (float): The effective snow intensity in mm/h
    - eff_ice_intensity (float): The effective ice intensity in mm/h

    Returns:
    - tuple: The summary text and the icon of the precipitation, None for each it
      doesn't have. Precipitation that is only possible has no Dark Sky icon.
    """
    rain_rate = eff_rain_intensity
    snow_rate = eff_snow_intensity
    ice_rate = eff_ice_intensity
    if math.isnan(
        rainAccum + snowAccum + sleetAccum + rain_rate + snow_rate + ice_rate
    ):
        # A missing amount counts as none, a missing intensity as what falls in the hour
        rainAccum = fill_missing(rainAccum, 0.0)
        snowAccum = fill_missing(snowAccum, 0.0)
        sleetAccum = fill_missing(sleetAccum, 0.0)
        rain_rate = fill_missing(rain_rate, rainAccum)
        snow_rate = fill_missing(snow_rate, snowAccum)
        ice_rate = fill_missing(ice_rate, sleetAccum)
    # Nothing at all (most hours)
    if not (rainAccum or snowAccum or sleetAccum or rain_rate or snow_rate or ice_rate):
        return None, None

    # Some past dates have no type for the current conditions
    if precipType not in KNOWN_PRECIP_TYPES:
        precipType = PRECIP_TYPES["none"]
    # Without a chance of precipitation it is taken as certain
    if math.isnan(pop):
        pop = 1

    # Accumulations (mm) and intensities (mm/h) under which it is a trace. Intensities
    # always use the hourly values.
    snow_rate_limit = HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM
    liquid_rate_limit = HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM
    if type == "week":
        snow_limit = DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM
        liquid_limit = DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM
    else:
        snow_limit, liquid_limit = snow_rate_limit, liquid_rate_limit

    # Snow is compared as a liquid equivalent using a 10:1 ratio
    total = rainAccum + (snowAccum / SNOW_TO_LIQUID_RATIO) + sleetAccum
    num_types = (snowAccum > 0) + (rainAccum > 0) + (sleetAccum > 0)
    peak_rate = max(rain_rate, snow_rate, ice_rate)
    # Several small accumulations of different types can add up
    adds_up = total >= liquid_limit and num_types > 1

    # What the type is judged by: accumulation, intensity and their limits.
    # Sleet and freezing rain share theirs, and a mixed hour can hold any type.
    rain = (rainAccum, rain_rate, liquid_limit, liquid_rate_limit)
    ice = (sleetAccum, ice_rate, liquid_limit, liquid_rate_limit)
    everything = (total, peak_rate, liquid_limit, liquid_rate_limit)
    judged_by = {
        PRECIP_TYPES["rain"]: rain,
        PRECIP_TYPES["none"]: rain,
        PRECIP_TYPES["snow"]: (snowAccum, snow_rate, snow_limit, snow_rate_limit),
        PRECIP_TYPES["sleet"]: ice,
        PRECIP_TYPES["ice"]: ice,
        PRECIP_TYPES["mixed"]: everything,
    }
    amount, rate, limit, rate_limit = judged_by.get(precipType, (0, 0, 0, 0))
    if precipType in judged_by and not (amount or rate) and type != "week":
        # The source files it under another type: the freezing rain of an ice storm has
        # the type "ice" but a rain rate in the current conditions of past dates
        amount, rate, limit, rate_limit = everything

    # Precipitation is only possible at a low chance, or when it is a trace. Weekly
    # summaries only describe days already chosen as having precipitation, so for them it
    # depends on the chance alone.
    possible = pop < PRECIP_PROB_THRESHOLD or (
        type != "week" and (0 < amount < limit or 0 < rate < rate_limit) and not adds_up
    )

    c_icon = None
    if pop >= PRECIP_PROB_THRESHOLD and (
        rainAccum > liquid_limit
        or rain_rate > liquid_rate_limit
        or snowAccum >= snow_limit
        or snow_rate > snow_rate_limit
        or sleetAccum >= liquid_limit
        or ice_rate > liquid_rate_limit
        or adds_up
    ):
        c_icon = icon_of(PRECIP_TEXTS[precipType][2], icon)

    level = 0
    if num_types > 2:
        precipType = PRECIP_TYPES["mixed"]
    if precipType != PRECIP_TYPES["mixed"]:
        falls = amount > 0 or rate > 0
        if precipType == PRECIP_TYPES["none"]:
            # An unknown type goes by everything that falls
            rate = peak_rate
            falls = total > 0 or rain_rate > 0 or snow_rate > 0 or ice_rate > 0
        if not falls:
            return None, c_icon
        limits = SNOW_LIMITS if precipType == PRECIP_TYPES["snow"] else LIQUID_LIMITS
        level = bisect_right(limits, rate)
    text = PRECIP_TEXTS[precipType][level]
    if possible:
        text = f"possible-{text}"
    if icon == "pirate" and (possible or precipType != PRECIP_TYPES["mixed"]):
        c_icon = icon_of(text, icon, isDayTime)
    return text, c_icon


def dominant_precip_type(rain, snow, sleet, freezing_rain, common_type, icon_set):
    """
    The main precipitation type of a window and the text of the second one.

    The type with the largest accumulation leads (mm; snow as depth) and the next
    one follows as plain "medium-..." text. Sleet and freezing rain count together
    as ice, named after the larger of the two (freezing rain on a tie). When rain,
    snow and ice all fall it is mixed, which the Dark Sky set shows as sleet.

    Parameters:
    - rain, snow, sleet, freezing_rain (float): Accumulations in mm.
    - common_type (str): The most common hourly type.
    - icon_set (str): Which icon set to use - Dark Sky or Pirate Weather.

    Returns:
    - tuple: (precipitation type, text of the second type or None)
    """
    ice_types = [
        (freezing_rain, PRECIP_TYPES["ice"], "medium-freezing-rain"),
        (sleet, PRECIP_TYPES["sleet"], "medium-sleet"),
    ]
    ice_types.sort(key=lambda entry: -entry[0])
    falling = [
        entry
        for entry in (
            (snow, PRECIP_TYPES["snow"], "medium-snow"),
            (rain, PRECIP_TYPES["rain"], "medium-rain"),
            (sleet + freezing_rain, *ice_types[0][1:]),
        )
        if entry[0] > 0
    ]
    if len(falling) == 3:
        return PRECIP_TYPES["mixed" if icon_set == "pirate" else "sleet"], None

    if len(falling) == 2:
        # On a tie the most common hourly type leads
        first, second = sorted(
            falling, key=lambda entry: (-entry[0], entry[1] != common_type)
        )
        return first[1], second[2]
    if sleet > 0 and freezing_rain > 0 and snow == 0:
        # Both kinds of ice, alone
        return ice_types[0][1], ice_types[1][2]

    # One type. The hours can say it is mixed, or not know it
    amounts = {"rain": rain, "snow": snow, "sleet": sleet, "ice": freezing_rain}
    if amounts.get(common_type, 1) > 0:
        return common_type, None
    return falling[0][1], None


def calculate_thunderstorm_text(
    cape: float,
    pop: float | None = None,
    lifted_index: float | None = None,
    cin: float | None = None,
    vertical_velocity: float | None = None,
    k_index: float | None = None,
    dewpoint: float | None = None,
    temperature: float | None = None,
) -> str | None:
    """Calculates the thunderstorm text using atmospheric stability indices and PoP.

    Every index that is available (not None or NaN) gives points on a sliding
    scale (THUNDERSTORM_INDICES); a strong cap, dry air and a low chance of
    precipitation then scale the score down to reduce false positives.

    Args:
        cape (float): Convective Available Potential Energy in J/kg.
        pop (float | None): Probability of Precipitation (0.0 to 1.0).
        lifted_index (float | None): Lifted Index in K.
        cin (float | None): Convective Inhibition in J/kg (negative by convention).
        vertical_velocity (float | None): Vertical velocity (omega) in Pa/s.
        k_index (float | None): K Index in K (°C equivalent).
        dewpoint (float | None): 2 m dewpoint temperature in °C.
        temperature (float | None): 2 m air temperature in °C.

    Returns:
        str | None: "thunderstorm", "possible-thunderstorm" or None.
    """
    # Below the lowest chance the score would be a fifth at most
    if pop is not None and pop <= THUNDERSTORM_POP["low"]:
        return None

    earned = available = 0.0
    values = (cape, lifted_index, k_index, vertical_velocity)
    for value, (points, none_at, all_at) in zip(values, THUNDERSTORM_INDICES):
        if value is not None and not math.isnan(value):
            available += points
            share = (value - none_at) / (all_at - none_at)
            if share > 0:
                earned += points * min(share, 1.0)

    if available < THUNDERSTORM_MIN_POINTS:
        return None
    score = (earned / available) * 100.0
    # What follows only lowers the score
    if score < THUNDERSTORM_SCORE["possible"]:
        return None

    suppressor = 1.0
    if cin is not None and cin <= CIN_THRESHOLDS["high"]:
        suppressor *= THUNDERSTORM_STRONG_CAP_SHARE
    elif cin is not None and cin <= CIN_THRESHOLDS["low"]:
        suppressor *= 1.0 - THUNDERSTORM_MODERATE_CAP_REDUCTION * _share(
            cin, CIN_THRESHOLDS
        )

    if temperature is not None and dewpoint is not None:
        depression = temperature - dewpoint
        if depression >= DEWPOINT_DEPRESSION_FOR_STORM["high"]:
            suppressor *= 0.0
        elif depression > DEWPOINT_DEPRESSION_FOR_STORM["low"]:
            suppressor *= 1.0 - THUNDERSTORM_DRY_AIR_REDUCTION * _share(
                depression, DEWPOINT_DEPRESSION_FOR_STORM
            )

    if pop is not None and pop < THUNDERSTORM_POP["high"]:
        # Smooth ramp-up to the full score
        suppressor *= THUNDERSTORM_MIN_POP_SHARE + (
            1 - THUNDERSTORM_MIN_POP_SHARE
        ) * _share(pop, THUNDERSTORM_POP)

    score *= suppressor
    if score >= THUNDERSTORM_SCORE["thunderstorm"]:
        return "thunderstorm"
    if score >= THUNDERSTORM_SCORE["possible"]:
        return "possible-thunderstorm"
    return None


def _share(value, limits):
    """How far a value lies between the low and the high limit, 0 to 1."""
    return (value - limits["low"]) / (limits["high"] - limits["low"])


def kelvin_from_celsius(celsius):
    """
    Converts Celsius to Kelvin.

    Parameters:
    - celsius (float): Temperature in Celsius

    Returns:
    - float: Temperature in Kelvin
    """
    return celsius + KELVIN_TO_CELSIUS


def estimate_snow_height(precipitation_mm, temperature_c, wind_speed_mps):
    """
    Estimates the depth of snow (in mm) from liquid precipitation, temperature, and wind speed.

    Parameters:
    - precipitation_mm (float): Liquid precipitation in millimeters
    - temperature_c (float): Air temperature in Celsius
    - wind_speed_mps (float): Wind speed in meters per second

    Returns:
    - float: Estimated snow depth in millimeters
    """
    snow_density_kg_m3 = estimate_snow_density(temperature_c, wind_speed_mps)
    # 1000 is a conversion factor from mm to grams (for density in kg/m^3)
    return precipitation_mm * LIQUID_DENSITY_CONVERSION / snow_density_kg_m3


def estimate_snow_density(temperature_c, wind_speed_mps):
    """
    Estimates the density of newly fallen snow (in kg/m^3) based on temperature and wind speed.
    This function is vectorized to handle numpy arrays.

    Args:
        temperature_c (float | np.ndarray): Air temperature in Celsius.
        wind_speed_mps (float | np.ndarray): Wind speed in meters per second.

    Returns:
        float | np.ndarray: Estimated snow density in kg/m^3.
    """
    c = SNOW_DENSITY_CONST
    kelvins = kelvin_from_celsius(temperature_c)
    kelvins = np.minimum(kelvins, c["max_kelvin"])

    wind_speed_exp = np.power(wind_speed_mps, c["wind_exp"])

    density_low_temp = c["density_base"] * (
        1 - c["low_temp_exp_coeff"] * np.exp(-c["low_temp_exp_factor"] * wind_speed_exp)
    )

    power_term = np.power(c["high_temp_power_base"] - kelvins, c["high_temp_power_exp"])

    density_high_temp = c["density_base"] * (
        1
        - c["high_temp_exp_coeff"]
        * np.exp(
            -c["high_temp_exp_factor2"] * power_term
            - c["high_temp_exp_factor"] * wind_speed_exp
        )
    )

    snow_density_kg_m3 = np.where(
        kelvins <= c["low_temp_threshold"], density_low_temp, density_high_temp
    )

    return np.maximum(snow_density_kg_m3, c["min_density"])
