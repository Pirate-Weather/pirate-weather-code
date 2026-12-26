# %% Script to contain the shared decisions behind the text summaries of the
# forecast data for Pirate Weather. Each decision is made here once, whichever
# summary (now, hour, next hour, half-day, day, next 24 hours or week) needs it:
#
#   what falls and how hard      calculate_precip_text, dominant_precip_type
#   fog, mist, haze or smoke     calculate_vis_text
#   breezy, windy, very windy    calculate_wind_text
#   sky cover                    sky_level, SKY_LEVELS
#   thunderstorms                calculate_thunderstorm_text
#   icon and seriousness         CONDITIONS, PRECIPITATION_TEXT_ICONS
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import NamedTuple

import numpy as np

from API.constants.api_const import PRECIP_TYPES
from API.constants.shared_const import KELVIN_TO_CELSIUS
from API.constants.text_const import (
    CAPE_THRESHOLDS,
    CIN_THRESHOLDS,
    CLOUD_COVER_THRESHOLDS,
    DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    DEWPOINT_DEPRESSION_FOR_STORM,
    FOG_THRESHOLD_METERS,
    HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    KI_THRESHOLDS,
    LI_THRESHOLDS,
    LIQUID_DENSITY_CONVERSION,
    MIST_THRESHOLD_METERS,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    SMOKE_CONCENTRATION_THRESHOLD_UGM3,
    SNOW_DENSITY_CONST,
    SNOW_INTENSITY_THRESHOLDS,
    SNOW_TO_LIQUID_RATIO,
    TEMP_DEWPOINT_SPREAD_FOR_FOG,
    TEMP_DEWPOINT_SPREAD_FOR_MIST,
    THUNDERSTORM_DRY_AIR_REDUCTION,
    THUNDERSTORM_FULL_POP,
    THUNDERSTORM_MIN_POINTS,
    THUNDERSTORM_MIN_POP_SHARE,
    THUNDERSTORM_MODERATE_CAP_REDUCTION,
    THUNDERSTORM_POINTS,
    THUNDERSTORM_SCORE,
    THUNDERSTORM_STRONG_CAP_SHARE,
    VV_THRESHOLDS,
    WIND_THRESHOLDS,
)


class Condition(NamedTuple):
    """How serious a condition is (see SEVERE), and its icon in either icon set."""

    severity: int
    darksky_icon: str
    pirate_icon: str


# When a summary has three conditions and room for two, the least serious goes.
# Severe ones are never left out.
SEVERE = 4

# Fog and wind, mildest first within each kind. The Dark Sky set only has "fog"
# and "wind".
CONDITIONS = {
    "haze": Condition(1, "fog", "haze"),
    "mist": Condition(1, "fog", "mist"),
    "smoke": Condition(2, "fog", "smoke"),
    "fog": Condition(SEVERE, "fog", "fog"),
    "light-wind": Condition(1, "wind", "breezy"),
    "medium-wind": Condition(2, "wind", "wind"),
    "heavy-wind": Condition(SEVERE, "wind", "dangerous-wind"),
}
VISIBILITY_TEXTS = ("haze", "mist", "smoke", "fog")
WIND_TEXTS = ("light-wind", "medium-wind", "heavy-wind")
WIND_LIMITS = tuple(WIND_THRESHOLDS[level] for level in ("light", "mid", "heavy"))

# Sky cover from clear to overcast: text, Dark Sky icon and Pirate icon. An icon
# ending in "-" has a day and a night version.
SKY_LEVELS = (
    ("clear", "clear-", "clear-"),
    ("very-light-clouds", "clear-", "mostly-clear-"),
    ("light-clouds", "partly-cloudy-", "partly-cloudy-"),
    ("medium-clouds", "partly-cloudy-", "mostly-cloudy-"),
    ("heavy-clouds", "cloudy", "cloudy"),
)
SKY_LIMITS = tuple(
    CLOUD_COVER_THRESHOLDS[level]
    for level in ("mostly_clear", "partly_cloudy", "mostly_cloudy", "cloudy")
)

# Intensity wording, lightest first, used for every precipitation type.
INTENSITY_LEVELS = ("very-light", "light", "medium", "heavy")
LIQUID_LIMITS = tuple(
    PRECIP_INTENSITY_THRESHOLDS[level] for level in ("light", "mid", "heavy")
)
SNOW_LIMITS = tuple(
    SNOW_INTENSITY_THRESHOLDS[level] for level in ("light", "mid", "heavy")
)

# Per-type wording and Pirate icon set icons for each entry in INTENSITY_LEVELS.
# Medium precipitation keeps the generic type icon. "none" is precipitation of an
# unknown type.
PRECIP_LEVEL_TEXT = {
    PRECIP_TYPES["rain"]: ("rain", ("drizzle", "light-rain", "rain", "heavy-rain")),
    PRECIP_TYPES["snow"]: ("snow", ("flurries", "light-snow", "snow", "heavy-snow")),
    PRECIP_TYPES["sleet"]: (
        "sleet",
        ("very-light-sleet", "light-sleet", "sleet", "heavy-sleet"),
    ),
    PRECIP_TYPES["ice"]: (
        "freezing-rain",
        (
            "freezing-drizzle",
            "light-freezing-rain",
            "sleet",
            "heavy-freezing-rain",
        ),
    ),
    PRECIP_TYPES["none"]: ("precipitation", ("precipitation",) * 4),
}
# The generic icon of each precipitation type, Dark Sky and Pirate
PRECIP_TYPE_ICONS = {
    PRECIP_TYPES["rain"]: ("rain", "rain"),
    PRECIP_TYPES["snow"]: ("snow", "snow"),
    PRECIP_TYPES["sleet"]: ("sleet", "sleet"),
    PRECIP_TYPES["ice"]: ("sleet", "sleet"),
    PRECIP_TYPES["mixed"]: ("sleet", "mixed"),
    PRECIP_TYPES["none"]: ("rain", "rain"),
}
# The icons of each text that states precipitation, Dark Sky and Pirate,
# strongest intensity first
PRECIPITATION_TEXT_ICONS = {
    **{
        f"{INTENSITY_LEVELS[level]}-{text}": (
            PRECIP_TYPE_ICONS[precip_type][0],
            level_icons[level],
        )
        for level in (3, 2, 1, 0)
        for precip_type, (text, level_icons) in (
            (PRECIP_TYPES["none"], PRECIP_LEVEL_TEXT[PRECIP_TYPES["none"]]),
            *PRECIP_LEVEL_TEXT.items(),
        )
    },
    "mixed-precipitation": PRECIP_TYPE_ICONS[PRECIP_TYPES["mixed"]],
    "thunderstorm": ("thunderstorm", "thunderstorm"),
}
# Icons that mean precipitation is expected (not just "possible-..."), in either set
PRECIPITATION_ICONS = frozenset().union(*PRECIPITATION_TEXT_ICONS.values())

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


def sky_level(cloud_cover):
    """The index in SKY_LEVELS of a cloud cover (0.0 to 1.0), clear when missing."""
    return bisect_left(SKY_LIMITS, cloud_cover)


def calculate_sky_icon(level, is_day, icon="darksky"):
    """The icon of an entry of SKY_LEVELS, for the day or the night."""
    sky_icon = SKY_LEVELS[level][2 if icon == "pirate" else 1]
    if sky_icon.endswith("-"):
        sky_icon += "day" if is_day else "night"
    return sky_icon


def condition_icon(text, icon="darksky"):
    """The icon of a fog or wind text in CONDITIONS, None without a text."""
    if text is None:
        return None
    condition = CONDITIONS[text]
    return condition.pirate_icon if icon == "pirate" else condition.darksky_icon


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
    - eff_rain_intensity (float | None): The effective rain intensity in mm/h
    - eff_snow_intensity (float | None): The effective snow intensity in mm/h
    - eff_ice_intensity (float | None): The effective ice intensity in mm/h

    Returns:
    - tuple: The summary text and the icon of the precipitation, None for each it
      doesn't have. Precipitation that is only possible has no Dark Sky icon.
    """
    # Nothing at all (most hours)
    rain_rate = eff_rain_intensity or 0
    snow_rate = eff_snow_intensity or 0
    ice_rate = eff_ice_intensity or 0
    if rainAccum == snowAccum == sleetAccum == rain_rate == snow_rate == ice_rate == 0:
        return None, None

    # Some past dates have no type for the current conditions
    if precipType not in KNOWN_PRECIP_TYPES:
        precipType = PRECIP_TYPES["none"]
    # Without a chance of precipitation it is taken as certain
    if math.isnan(pop):
        pop = 1
    likely = pop >= PRECIP_PROB_THRESHOLD

    # Accumulations (mm) and intensities (mm/h) from which precipitation has an
    # icon. Intensities always use the hourly values.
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

    # What the type is judged by: accumulation, intensity and their icon limits.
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
    if precipType in PRECIP_LEVEL_TEXT and not (amount or rate) and type != "week":
        # The source files it under another type: the freezing rain of an ice storm has
        # the type "ice" but a rain rate in the current conditions of past dates
        amount, rate, limit, rate_limit = everything

    # Precipitation is only possible at a low chance, or when there is too little
    # for an icon. Weekly summaries only describe days already chosen as having
    # precipitation, so for them it depends on the chance alone.
    possible = not likely or (
        type != "week" and (0 < amount < limit or 0 < rate < rate_limit) and not adds_up
    )

    is_pirate = icon == "pirate"
    c_icon = None
    if likely and (
        rainAccum > liquid_limit
        or rain_rate > liquid_rate_limit
        or snowAccum >= snow_limit
        or snow_rate > snow_rate_limit
        or sleetAccum >= liquid_limit
        or ice_rate > liquid_rate_limit
        or adds_up
    ):
        c_icon = PRECIP_TYPE_ICONS.get(precipType, (precipType, precipType))[is_pirate]

    if num_types > 2 or precipType == PRECIP_TYPES["mixed"]:
        # There is no possible-mixed icon, so it uses the possible sleet icon
        c_text, type_text = "mixed-precipitation", "sleet"
    else:
        falls = amount > 0 or rate > 0
        if precipType == PRECIP_TYPES["none"]:
            # An unknown type goes by everything that falls
            rate = peak_rate
            falls = total > 0 or rain_rate > 0 or snow_rate > 0 or ice_rate > 0
        if not falls:
            return None, c_icon
        type_text, level_icons = PRECIP_LEVEL_TEXT[precipType]
        limits = SNOW_LIMITS if precipType == PRECIP_TYPES["snow"] else LIQUID_LIMITS
        level = bisect_right(limits, rate)
        c_text = f"{INTENSITY_LEVELS[level]}-{type_text}"
        if is_pirate:
            c_icon = level_icons[level]

    if possible:
        c_text = "possible-" + c_text
        if is_pirate:
            c_icon = f"possible-{type_text}-{'day' if isDayTime else 'night'}"
    return c_text, c_icon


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
        return PRECIP_TYPES["sleet" if icon_set != "pirate" else "mixed"], None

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


def calculate_wind_text(wind):
    """The text of a wind speed in m/s, None when it is light or missing."""
    level = 0 if math.isnan(wind) else bisect_right(WIND_LIMITS, wind)
    return WIND_TEXTS[level - 1] if level else None


def calculate_vis_text(vis, temp, dewPoint, wind_speed, smoke=0):
    """
    Calculates the visibility text.
    All inputs are expected in SI units (meters for visibility, Celsius for temperature).

    Parameters:
    - vis (float) - The visibility in meters
    - temp (float) - The ambient temperature in Celsius
    - dewPoint (float) - The dew point temperature in Celsius
    - wind_speed (float) - Wind speed in m/s
    - smoke (float) - Surface smoke concentration in ug/m3, missing as no smoke

    Returns:
    - str | None: One of VISIBILITY_TEXTS. None in clear air, or when the
      visibility, temperature or dew point is missing.
    """
    if not vis < MIST_THRESHOLD_METERS or math.isnan(temp) or math.isnan(dewPoint):
        return None
    # Strong winds mix out fog and mist
    calm = not wind_speed >= WIND_THRESHOLDS["light"]
    spread = temp - dewPoint
    if calm and vis < FOG_THRESHOLD_METERS and spread <= TEMP_DEWPOINT_SPREAD_FOR_FOG:
        return "fog"
    if smoke >= SMOKE_CONCENTRATION_THRESHOLD_UGM3:
        return "smoke"
    if spread > TEMP_DEWPOINT_SPREAD_FOR_MIST:
        return "haze"
    return "mist" if calm else None


def calculate_thunderstorm_text(
    cape: float,
    pop: float | None = None,
    icon: str = "darksky",
    is_day: bool = True,
    lifted_index: float | None = None,
    cin: float | None = None,
    vertical_velocity: float | None = None,
    k_index: float | None = None,
    dewpoint: float | None = None,
    temperature: float | None = None,
) -> tuple[str | None, str | None]:
    """Calculates thunderstorm text and icon using atmospheric stability indices and PoP.

    Every index that is available (not None or NaN) gives points on a sliding
    scale (THUNDERSTORM_INDICES); a strong cap, dry air and a low chance of
    precipitation then scale the score down to reduce false positives.

    Args:
        cape (float): Convective Available Potential Energy in J/kg.
        pop (float | None): Probability of Precipitation (0.0 to 1.0).
        icon (str): Icon set to use — "darksky" or "pirate".
        is_day (bool): Whether it is currently daytime (controls pirate icon variants).
        lifted_index (float | None): Lifted Index in K.
        cin (float | None): Convective Inhibition in J/kg (negative by convention).
        vertical_velocity (float | None): Vertical velocity (omega) in Pa/s.
        k_index (float | None): K Index in K (°C equivalent).
        dewpoint (float | None): 2 m dewpoint temperature in °C.
        temperature (float | None): 2 m air temperature in °C.

    Returns:
        tuple[str | None, str | None]: Thunderstorm text and icon.
    """
    earned = available = 0.0
    values = (cape, lifted_index, k_index, vertical_velocity)
    for value, (points, none_at, all_at) in zip(values, THUNDERSTORM_INDICES):
        if value is not None and not math.isnan(value):
            available += points
            share = (value - none_at) / (all_at - none_at)
            if share > 0:
                earned += points * min(share, 1.0)

    if available < THUNDERSTORM_MIN_POINTS:
        return None, None
    score = (earned / available) * 100.0
    # What follows only lowers the score
    if score < THUNDERSTORM_SCORE["possible"]:
        return None, None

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

    if pop is not None and pop <= PRECIP_PROB_THRESHOLD:
        suppressor *= (
            THUNDERSTORM_MIN_POP_SHARE  # Heavy penalty for low PoP environments
        )
    elif pop is not None and pop < THUNDERSTORM_POP["high"]:
        # Smooth ramp-up to the full score
        suppressor *= THUNDERSTORM_MIN_POP_SHARE + (
            1 - THUNDERSTORM_MIN_POP_SHARE
        ) * _share(pop, THUNDERSTORM_POP)

    score *= suppressor
    if score >= THUNDERSTORM_SCORE["thunderstorm"]:
        return "thunderstorm", "thunderstorm"
    if score < THUNDERSTORM_SCORE["possible"]:
        return None, None
    if icon != "pirate":
        return "possible-thunderstorm", None
    return "possible-thunderstorm", (
        f"possible-thunderstorm-{'day' if is_day else 'night'}"
    )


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
