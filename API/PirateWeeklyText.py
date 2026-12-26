# %% Script to contain the functions that can be used to generate the weekly text summary of the forecast data for Pirate Weather

import datetime
from itertools import groupby

import numpy as np

from API.constants.api_const import PRECIP_TYPES
from API.constants.shared_const import MISSING_DATA
from API.constants.text_const import (
    DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    DEFAULT_POP,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    SNOW_INTENSITY_THRESHOLDS,
)
from API.PirateDailyText import get_zone
from API.PirateTextHelper import (
    INTENSITY_LEVELS,
    PRECIP_LEVEL_TEXT,
    PRECIPITATION_ICONS,
    calculate_precip_text,
    calculate_thunderstorm_text,
    most_common,
)

WEEK_DAYS_MINUS_ONE = 6
WEEK_DAYS = 7
WEEK_DAYS_PLUS_ONE = 8
MIN_THUNDERSTORM_DAYS = 2
# Highs that all fall within this range (°C) are "steady around" their mean
# rather than rising, falling, peaking or valleying.
STEADY_TEMPERATURE_RANGE_C = 2
# A week without precipitation mentions a condition lasting at least this many days
MIN_CONDITION_DAYS = 2
# Summary text keys, most severe first, in the order calculate_vis_text and
# calculate_wind_text choose them
VISIBILITY_TEXTS = ("fog", "smoke", "mist", "haze")
WIND_TEXTS = ("heavy-wind", "medium-wind", "light-wind")
# Summary text keys that state precipitation (strongest intensity first), and the
# hedged ones
PRECIPITATION_TEXTS = (
    *(
        f"{level}-{text}"
        for level in reversed(INTENSITY_LEVELS)
        for text in ("precipitation", *(text for text, _ in PRECIP_LEVEL_TEXT.values()))
    ),
    "mixed-precipitation",
    "thunderstorm",
)
POSSIBLE_PRECIPITATION_TEXTS = {f"possible-{text}" for text in PRECIPITATION_TEXTS}
# The ones that can be a trace, unlike stronger, icy or thundery precipitation
LIGHT_PRECIPITATION_TEXTS = {
    f"{level}-{text}"
    for level in INTENSITY_LEVELS[:2]
    for text in ("precipitation", "rain", "snow")
}
# The Dark Sky and Pirate icon of each precipitation text
PRECIPITATION_TEXT_ICONS = {
    "mixed-precipitation": (PRECIP_TYPES["mixed"], PRECIP_TYPES["mixed"]),
    "thunderstorm": ("thunderstorm", "thunderstorm"),
    **{
        f"{level}-{text}": (type_icon, level_icon or type_icon)
        for precip_type, (text, level_icons) in PRECIP_LEVEL_TEXT.items()
        for type_icon in (
            PRECIP_TYPES["sleet"]
            if precip_type == PRECIP_TYPES["ice"]
            else precip_type,
        )
        for level, level_icon in zip(INTENSITY_LEVELS, level_icons, strict=True)
    },
}
PIRATE_CONDITION_ICONS = {
    "fog": "fog",
    "smoke": "smoke",
    "mist": "mist",
    "haze": "haze",
    "heavy-wind": "dangerous-wind",
    "medium-wind": "wind",
    "light-wind": "breezy",
}


def _combined_precip_type(precipitation_days):
    """
    The precipitation type for a set of days, or "mixed-precipitation" if they differ.

    Days without a known type ("none") don't make the week mixed; they can be
    included because their daily icon shows precipitation.

    Parameters:
    - precipitation_days (arr): Entries of the precipitation days array ([index, day name, day])

    Returns:
    - str: The shared precipitation type, "none", or "mixed-precipitation".
    """
    known_types = {
        day[2]["precipType"]
        for day in precipitation_days
        if day[2]["precipType"] != PRECIP_TYPES["none"]
    }
    if not known_types:
        return PRECIP_TYPES["none"]
    if len(known_types) == 1:
        return known_types.pop()
    return "mixed-precipitation"


def _day_run_items(run):
    """
    Describes a run of consecutive precipitation days.

    Parameters:
    - run (arr): Consecutive entries of the precipitation days array ([index, day name, day])

    Returns:
    - list: ["through", first, last] for three or more days, otherwise the
      individual day names.
    """
    if len(run) > 2:
        return [["through", run[0][1], run[-1][1]]]
    return [day[1] for day in run]


def _day_range_phrase(days):
    """
    Describes two or more days of the week.

    Parameters:
    - days (arr): Entries of the week ([index, day name, day]), in order.

    Returns:
    - wText (str | list): The days, e.g. ["through", "today", "friday"].
    - wWeekend (bool): If wText is the over-weekend text.
    """
    if len(days) == 2:
        if (days[0][1] == "saturday" and days[1][1] == "sunday") or (
            days[0][1] == "tomorrow" and days[1][1] == "sunday"
        ):
            # Days on the weekend use the over weekend text
            return "over-weekend", True
        # Join the days together with an and
        return ["and", days[0][1], days[1][1]], False

    if days[-1][0] - days[0][0] == len(days) - 1:
        return ["through", days[0][1], days[-1][1]], False

    # Describe each run of consecutive days. Two items are joined with "and";
    # three or more use "list" rather than nested "and"s ("today through Sunday,
    # Tuesday and Thursday").
    day_items = []
    for _, run in groupby(enumerate(days), lambda item: item[1][0] - item[0]):
        day_items.extend(_day_run_items([day for _, day in run]))

    if len(day_items) == 2:
        return ["and", day_items[0], day_items[1]], False
    return ["list", *day_items], False


def _text_keys(text):
    """The translation keys in a summary's text tree."""
    if isinstance(text, str):
        return {text}
    if isinstance(text, list):
        return set().union(*(_text_keys(item) for item in text))
    return set()


def _first_precipitation_text(text):
    """The first certain precipitation in a summary's text tree, its main type, or
    None. The expected amount ("1-3 cm of snow") names a type without its intensity."""
    if isinstance(text, str):
        return text if text in PRECIPITATION_TEXTS else None
    if not isinstance(text, list) or text[0] == "of-expected":
        return None
    return next(filter(None, map(_first_precipitation_text, text)), None)


def _reaches_daily_accumulation(day):
    """Whether a day (SI units) is likely to reach the daily accumulation thresholds."""
    return day["precipProbability"] >= PRECIP_PROB_THRESHOLD and (
        (
            day["precipType"] == PRECIP_TYPES["snow"]
            and day["snowAccumulation"] >= DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM
        )
        or (
            day["precipType"] == PRECIP_TYPES["rain"]
            and day["liquidAccumulation"] >= DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM
        )
        or (
            day["precipType"] in (PRECIP_TYPES["sleet"], PRECIP_TYPES["ice"])
            and day["iceAccumulation"] >= DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM
        )
    )


def _precipitation_days(week_days):
    """
    The days the week's precipitation is on, and whether any of it is certain.

    The days' own summaries decide, so the week doesn't name a day whose summary
    is dry or leave out one that states precipitation. Their 6am-6am window puts
    rain before 6am on the day before, unlike the midnight totals, and their icon
    can be the wind's or the fog's. A day that only says "possible" also has to
    reach the daily accumulation thresholds. If no summary mentions precipitation
    the totals decide alone, but only as possible precipitation.

    Parameters:
    - week_days (arr): Entries of the week ([index, day name, day]).

    Returns:
    - tuple: (entries of the days with precipitation, whether any is certain)
    """
    days = []
    any_certain = False
    for entry in week_days:
        day = entry[2]
        keys = _text_keys(day.get("summaryText"))
        # "Possible flurries and rain" is only possible, though its second type
        # isn't hedged; "light rain, with possible thunderstorms" is certain, as is
        # any day with certain thunderstorms
        is_hedged = "thunderstorm" not in keys and bool(
            keys & POSSIBLE_PRECIPITATION_TEXTS - {"possible-thunderstorm"}
        )
        if keys:
            is_certain = bool(keys.intersection(PRECIPITATION_TEXTS)) and not is_hedged
            is_possible = bool(keys & POSSIBLE_PRECIPITATION_TEXTS)
        else:  # The day's text generation failed
            is_certain = day["icon"] in PRECIPITATION_ICONS
            is_possible = True
        if is_certain or (is_possible and _reaches_daily_accumulation(day)):
            days.append(entry)
            any_certain = any_certain or is_certain or not keys
    return days or [
        entry for entry in week_days if _reaches_daily_accumulation(entry[2])
    ], any_certain


def _is_trace_day(day):
    """Whether a day has too little precipitation to replace a dry week's notable
    condition: no precipitation icon, under the daily accumulation, and a summary
    that states at most light rain or snow."""
    is_mixed_day = day["precipType"] == PRECIP_TYPES["mixed"] and (
        day["liquidAccumulation"]
        + day["snowAccumulation"] / 10
        + day["iceAccumulation"]
        >= DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM
    )
    stated = _text_keys(day.get("summaryText")).intersection(PRECIPITATION_TEXTS)
    return not (
        day["icon"] in PRECIPITATION_ICONS
        or _reaches_daily_accumulation(day)
        or is_mixed_day
        or stated - LIGHT_PRECIPITATION_TEXTS
    )


def _dry_week_condition(week_days, icon):
    """
    Describes the most notable condition of a week without precipitation.

    Conditions are read from each day's summary rather than its icon, which in
    the Dark Sky set is "fog" for mist, haze and smoke as well. They are ranked as
    in the daily summary (calculate_day_text): lasting the whole window, then the
    earliest start, then visibility ahead of wind. A week only keeps one, as its
    temperature sentence follows.

    Parameters:
    - week_days (arr): Entries of the week ([index, day name, day]).
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple | None: (summary, icon) of the condition, or None if no condition
      reaches MIN_CONDITION_DAYS.
    """
    day_keys = [_text_keys(day[2].get("summaryText")) for day in week_days]

    candidates = []
    for priority, condition_texts in enumerate((VISIBILITY_TEXTS, WIND_TEXTS)):
        condition_set = set(condition_texts)
        days = [
            day
            for day, keys in zip(week_days, day_keys, strict=True)
            if keys & condition_set
        ]
        if len(days) >= MIN_CONDITION_DAYS:
            seen = set().union(*day_keys) & condition_set
            candidates.append(
                {
                    "all_week": len(days) == len(week_days),
                    "start_idx": days[0][0],
                    "priority": priority,
                    "days": days,
                    "text": next(text for text in condition_texts if text in seen),
                }
            )
    if not candidates:
        return None

    best = min(
        candidates, key=lambda c: (not c["all_week"], c["start_idx"], c["priority"])
    )
    if best["all_week"]:
        summary = ["for-week", best["text"]]
    else:
        days_text, is_weekend = _day_range_phrase(best["days"])
        summary = (
            [days_text, best["text"]]
            if is_weekend
            else ["during", best["text"], days_text]
        )

    if icon == "pirate":
        return summary, PIRATE_CONDITION_ICONS[best["text"]]
    return summary, "fog" if best["text"] in VISIBILITY_TEXTS else "wind"


def _week_precip_text(precipitationDays, accums, max_pop, intensities, icon):
    """
    The precipitation words and icon for the week's precipitation days.

    Parameters:
    - precipitationDays (arr): Entries of the days with precipitation.
    - accums (tuple): Total rain, snow and ice accumulation of the days in mm.
    - max_pop (float): Their highest probability of precipitation.
    - intensities (tuple): Their maximum rain, snow and ice intensity in mm/h.
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple: (text, icon), the icon None for only possible precipitation.
    """
    precip_type = _combined_precip_type(precipitationDays)
    # If the types are not the same then use the mixed precipitation text and icon (as is how Dark Sky did it)
    if precip_type == "mixed-precipitation":
        if max_pop < PRECIP_PROB_THRESHOLD:
            return "possible-mixed-precipitation", None
        return "mixed-precipitation", "mixed"

    text, c_icon = calculate_precip_text(
        precip_type,
        "week",
        *accums,
        max_pop,
        icon,
        "both",
        eff_rain_intensity=intensities[0],
        eff_snow_intensity=intensities[1],
        eff_ice_intensity=intensities[2],
    )
    # Precipitation before 6am is in the day before's summary but not in its
    # midnight totals, and a day can miss the rate of the week's type: take the
    # words from the summaries then
    rate_key = {
        PRECIP_TYPES["rain"]: "rainIntensityMax",
        PRECIP_TYPES["snow"]: "snowIntensityMax",
        PRECIP_TYPES["sleet"]: "iceIntensityMax",
        PRECIP_TYPES["ice"]: "iceIntensityMax",
    }.get(precip_type)
    if text is None or any(
        np.isnan(day[2].get(rate_key, 0)) for day in precipitationDays
    ):
        texts = [
            _first_precipitation_text(day[2].get("summaryText"))
            for day in precipitationDays
        ]
        stated = min(filter(None, texts), key=PRECIPITATION_TEXTS.index, default=None)
        if stated is not None:
            icons = PRECIPITATION_TEXT_ICONS.get(stated, ("rain", "precipitation"))
            return stated, icons[icon == "pirate"]
    return text, c_icon


def calculate_summary_text(
    precipitation,
    rain_accum,
    snow_accum,
    ice_accum,
    icon,
    max_rain_intensity,
    max_snow_intensity,
    max_ice_intensity,
    max_pop,
):
    """
    Calculates the precipitation summary if there are between 1 and 8 days of precipitation.
    Intensities are expected in SI units (mm/h).

    Parameters:
    - precipitation (arr): An array of arrays that contain the days with precipitation if there are any. The inner array contains: The index in the week array, the day of the week and the precipitation type
    - rain_accum (float): The total rain accumulation for the week in mm
    - snow_accum (float): The total snow accumulation for the week in mm
    - ice_accum (float): The total ice accumulation for the week in mm
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather
    - max_rain_intensity (float): The maximum precipitation intensity for the week in mm/h
    - max_snow_intensity (float): The maximum snow intensity for the week in mm/h
    - max_ice_intensity (float): The maximum ice intensity for the week in mm/h
    - max_pop (float): The highest probability of precipitation on the precipitation days

    Returns:
    - precipSummary (arr): A summary of the precipitation for the week.
    - wIcon (str): The textual summary of conditions (Drizzle, Sleet, etc.).
    - wWeekend (bool): If the summary includes over-weekend or not
    - c_icon (str): The icon representing the conditions for the week.
    """

    thuText = None
    maxCape = MISSING_DATA
    minLi = None
    maxCin = None
    maxKi = None
    max_vvel = None
    dewpointAtMaxInstability = None
    tempAtMaxInstability = None
    numThunderstormDays = 0

    # Loop through each index in the precipitation array
    for day in precipitation:
        if "cape" in day[2]:
            # Calculate the maximum cape for the week
            # Track maximum CAPE across precipitation days
            if np.isnan(maxCape):
                if not np.isnan(day[2]["cape"]):
                    maxCape = day[2]["cape"]
                    tempAtMaxInstability = day[2].get("temperatureHigh")
                    dewpointAtMaxInstability = day[2].get("dewPoint")
            elif not np.isnan(day[2]["cape"]) and day[2]["cape"] > maxCape:
                maxCape = day[2]["cape"]
                tempAtMaxInstability = day[2].get("temperatureHigh")
                dewpointAtMaxInstability = day[2].get("dewPoint")

        # Most-unstable (minimum) Lifted Index across precipitation days
        day_li = day[2].get("liftedIndexMin")
        if (
            day_li is not None
            and not np.isnan(day_li)
            and (minLi is None or day_li < minLi)
        ):
            minLi = day_li

        # Least-inhibiting (maximum/least-negative) CIN across precipitation days
        day_cin = day[2].get("convectiveInhibitionMax")
        if (
            day_cin is not None
            and not np.isnan(day_cin)
            and (maxCin is None or day_cin > maxCin)
        ):
            maxCin = day_cin

        # Higest vertical velocity for the week
        day_vvel = day[2].get("verticalVelocityMin")
        if (
            day_vvel is not None
            and not np.isnan(day_vvel)
            and (max_vvel is None or day_vvel < max_vvel)
        ):
            max_vvel = day_vvel

        # Maximum K Index across precipitation days
        day_ki = day[2].get("kIndexMax")
        if (
            day_ki is not None
            and not np.isnan(day_ki)
            and (maxKi is None or day_ki > maxKi)
        ):
            maxKi = day_ki

        # Calculate the number of days with thunderstorms forecasted
        if day[2]["icon"] == "thunderstorm":
            numThunderstormDays += 1

    wIcon, c_icon = _week_precip_text(
        precipitation,
        (rain_accum, snow_accum, ice_accum),
        max_pop,
        (max_rain_intensity, max_snow_intensity, max_ice_intensity),
        icon,
    )

    # If there are any days with thunderstorms occurring then calculate the text
    if numThunderstormDays > 0:
        thuText = calculate_thunderstorm_text(
            maxCape,
            mode="summary",
            lifted_index=minLi,
            cin=maxCin,
            vertical_velocity=max_vvel,
            k_index=maxKi,
            dewpoint=dewpointAtMaxInstability,
            temperature=tempAtMaxInstability,
        )

    # If more than half the days with precipitation show thurnderstorms then set the icon to thunderstorm and add it in front of the precipitation text
    if thuText is not None and numThunderstormDays >= (
        len(precipitation) / MIN_THUNDERSTORM_DAYS
    ):
        c_icon = "thunderstorm"
        wIcon = ["and", thuText, wIcon]
    # Otherwise show it after the text and use the possible text instead
    elif thuText is not None:
        wIcon = ["and", wIcon, "possible-thunderstorm"]

    wText, wWeekend = _day_range_phrase(precipitation)

    return wIcon, wText, wWeekend, c_icon


def calculate_precip_summary(
    precipitation,
    precipitationDays,
    icons,
    rain_accum,
    snow_accum,
    ice_accum,
    max_pop,
    max_rain_intensity,
    max_snow_intensity,
    max_ice_intensity,
    icon="darksky",
    week_days=(),
):
    """
    Calculates the weekly precipitation summary.
    Intensities are expected in SI units (mm/h).

    Parameters:
    - precipitation (bool): If precipitation is occuring during the week or not
    - precipitationDays (arr): An array of arrays that contain the days with precipitation if there are any. The inner array contains: The index in the week array, the day of the week and the precipitation type
    - icons (arr): An array of the daily icons
    - rain_accum (float): The total rain accumulation for the week in mm
    - snow_accum (float): The total snow accumulation for the week in mm
    - ice_accum (float): The total ice accumulation for the week in mm
    - max_pop (float): The highest probability of precipitation on the precipitation days
    - max_rain_intensity (float): The maximum rain intensity for the week in mm/h
    - max_snow_intensity (float): The maximum snow intensity for the week in mm/h
    - max_ice_intensity (float): The maximum ice intensity for the week in mm/h
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather
    - week_days (arr): Every day of the week ([index, day name, day]), for a dry week's conditions

    Returns:
    - precipSummary (arr): A summary of the precipitation for the week.
    - c_icon (str): An string representing the conditions for the week.
    """

    c_icon = None

    if not precipitation:
        # If there has been no precipitation use the no precipitation text.
        precipSummary = ["for-week", "no-precipitation"]
        # If there has been any fog forecast during the week show that icon, then the wind icon otherwise use the most common icon during the week

        if "fog" in icons:
            c_icon = "fog"
        elif "dangerous-wind" in icons:
            c_icon = "dangerous-windy"
        elif "wind" in icons:
            c_icon = "wind"
        elif "breezy" in icons:
            c_icon = "breezy"
        else:
            c_icon = most_common(icons)

        # A notable condition says more than the absence of precipitation
        condition = _dry_week_condition(week_days, icon)
        if condition is not None:
            precipSummary, c_icon = condition
    elif len(precipitationDays) == 1:
        text, c_icon = _week_precip_text(
            precipitationDays,
            (rain_accum, snow_accum, ice_accum),
            max_pop,
            (max_rain_intensity, max_snow_intensity, max_ice_intensity),
            icon,
        )
        precipSummary = ["during", text, precipitationDays[0][1]]
    elif 1 < len(precipitationDays) < 8:
        # If between 1 and 8 days have precipitation call the function to calculate the summary text using the precipitation array.
        wIcon, wSummary, wWeekend, c_icon = calculate_summary_text(
            precipitationDays,
            rain_accum,
            snow_accum,
            ice_accum,
            icon,
            max_rain_intensity,
            max_snow_intensity,
            max_ice_intensity,
            max_pop,
        )

        # Check if the summary has the over-weekend text
        if not wWeekend:
            precipSummary = ["during", wIcon, wSummary]
        else:
            precipSummary = [wSummary, wIcon]
    elif len(precipitationDays) == 8:
        text, c_icon = _week_precip_text(
            precipitationDays,
            (rain_accum, snow_accum, ice_accum),
            max_pop,
            (max_rain_intensity, max_snow_intensity, max_ice_intensity),
            icon,
        )
        # Since precipitation is occuring everyday use the for week text instead of through
        precipSummary = ["for-week", text]

    return precipSummary, c_icon


def calculate_temp_summary(highTemp, lowTemp, weekArr, unitSystem="si"):
    """
    Calculates the temperature summary for the week.
    Temperatures in highTemp and lowTemp are in Celsius (SI units).
    Display values are converted based on unitSystem.

    Parameters:
    - highTemp (arr): An array that contains [index, day_name, temperature_celsius].
    - lowTemp (arr): An array that contains [index, day_name, temperature_celsius].
    - weekArr (arr): The array of week data
    - unitSystem (str): Unit system for display ("us", "si", "ca", "uk")

    Returns:
    - arr: A summary of the temperature for the week.
    """

    # Determine unit string and convert temperature if needed
    if unitSystem == "us":
        temp_unit_str = "fahrenheit"
        # Convert Celsius to Fahrenheit for display
        high_temp_display = round(highTemp[2] * 9 / 5 + 32)
        low_temp_display = round(lowTemp[2] * 9 / 5 + 32)
    else:  # si, ca, uk all use Celsius
        temp_unit_str = "celsius"
        high_temp_display = round(highTemp[2])
        low_temp_display = round(lowTemp[2])

    # If the highs hardly change over the week, say they are steady around
    # their mean. highTemp and lowTemp are the warmest and coolest highs.
    if highTemp[2] - lowTemp[2] <= STEADY_TEMPERATURE_RANGE_C:
        mean_high = np.nanmean([day["temperatureHigh"] for day in weekArr])
        if unitSystem == "us":
            mean_high = mean_high * 9 / 5 + 32
        return ["temperatures-steady", [temp_unit_str, round(mean_high)]]

    # If the temperature is increasing everyday or if the lowest temperatue is at the start of the week and the highest temperature is at the end of the week use the rising text
    if all(
        weekArr[i]["temperatureHigh"] < weekArr[i + 1]["temperatureHigh"]
        for i in range(WEEK_DAYS)
    ) or (highTemp[0] >= WEEK_DAYS_MINUS_ONE and lowTemp[0] <= 1):
        # Set the temperature summary
        return [
            "temperatures-rising",
            [temp_unit_str, high_temp_display],
            highTemp[1],
        ]
    # If the temperature is decreasing everyday or if the lowest temperatue is at the end of the week and the highest temperature is at the start of the week use the rising text
    elif all(
        weekArr[i]["temperatureHigh"] > weekArr[i + 1]["temperatureHigh"]
        for i in range(WEEK_DAYS)
    ) or (highTemp[0] <= 1 and lowTemp[0] >= WEEK_DAYS_MINUS_ONE):
        return [
            "temperatures-falling",
            [temp_unit_str, low_temp_display],
            lowTemp[1],
        ]
    # If the lowest temperatue is in the middle of the week and the highest temperature is at the start or end of the week use the valleying text
    elif (highTemp[0] <= 1 or highTemp[0] >= WEEK_DAYS_MINUS_ONE) and 0 < lowTemp[
        0
    ] < WEEK_DAYS:
        return [
            "temperatures-valleying",
            [temp_unit_str, low_temp_display],
            lowTemp[1],
        ]
    else:
        # Otherwise use the peaking text
        return [
            "temperatures-peaking",
            [temp_unit_str, high_temp_display],
            highTemp[1],
        ]


def calculate_weekly_text(
    weekArr, timeZone, unitSystem="si", icon="darksky", relative_day_names=True
):
    """
    Calculates the weekly summary given an array of weekdays.
    All inputs are expected in SI units (mm/h for intensity, Celsius for temperature).
    Display values are converted based on unitSystem.

    Parameters:
    - weekArr (arr): An array of the weekdays (in SI units)
    - timeZone (string): The timezone for the current location
    - unitSystem (str): Unit system for display ("us", "si", "ca", "uk")
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather
    - relative_day_names (bool): Name the days from today ("today", "tomorrow",
      "next Monday"), as a forecast starting today does. False names each day
      by its weekday, for a requested range of dates (Time Machine, future dates).

    Returns:
    - c_text (arr): The precipitation and temperature summary for the week.
    - c_icon (str): The icon representing the conditions for the week.
    """

    # Variables to use in calculating the weekly summary
    c_icon = None
    c_text = None
    precipSummary = ""
    highTemp = []
    lowTemp = []
    icons = []
    week_days = []
    tempSummary = ""
    zone = get_zone(timeZone)

    # Loop through the week array
    for idx, day in enumerate(weekArr):
        # Add the daily icon to the list of weekly icons
        icons.append(day["icon"])
        # Determine the day of the week based on the epoch timestamp and the locations timezone
        dayDate = datetime.datetime.fromtimestamp(day["time"], zone)
        weekday = dayDate.strftime("%A").lower()

        # Correct missing data for precipProbability
        if np.isnan(day["precipProbability"]):
            day["precipProbability"] = DEFAULT_POP

        if not relative_day_names:
            # A range of up to eight days can only repeat its first weekday, on
            # its last day, which is then "next Monday" as in a forecast's week.
            if idx > 0 and weekday == week_days[0][1]:
                weekday = "next-" + weekday
        # First index is always today, second index is always tomorrow and the last index has the next- text at the start
        elif idx == 0:
            weekday = "today"
        elif idx == 1:
            weekday = "tomorrow"
        elif idx == len(weekArr) - 1:
            weekday = "next-" + weekday

        week_days.append([idx, weekday, day])

        # Determine the highest temperature of the week and record the index in the array, the day it occured on, and the temperature (in Celsius)
        if not highTemp or day["temperatureHigh"] > highTemp[2]:
            highTemp = [idx, weekday, day["temperatureHigh"]]

        # Determine the lowest temperature of the week and record the index in the array, the day it occured on, and the temperature (in Celsius)
        if not lowTemp or day["temperatureHigh"] < lowTemp[2]:
            lowTemp = [idx, weekday, day["temperatureHigh"]]

    precipitationDays, any_certain = _precipitation_days(week_days)
    # "Windy throughout the week" rather than "Drizzle on Sunday"
    if (
        all(_is_trace_day(day) for day in weekArr)
        and _dry_week_condition(week_days, icon) is not None
    ):
        precipitationDays = []

    def precipitation_peak(key, unknown=0):
        """The highest value over the precipitation days, ignoring missing ones, or
        ``unknown`` when every day's is missing."""
        values = [day[2].get(key, 0) for day in precipitationDays]
        return max((value for value in values if not np.isnan(value)), default=unknown)

    precipSummary, c_icon = calculate_precip_summary(
        bool(precipitationDays),
        precipitationDays,
        icons,
        sum(day[2]["liquidAccumulation"] for day in precipitationDays),
        sum(day[2]["snowAccumulation"] for day in precipitationDays),
        sum(day[2]["iceAccumulation"] for day in precipitationDays),
        # Only possible on every day, so only possible for the week
        precipitation_peak("precipProbability") if any_certain else 0,
        # Without any rate plain "rain" or "snow", neither light nor heavy
        precipitation_peak("rainIntensityMax", PRECIP_INTENSITY_THRESHOLDS["mid"]),
        precipitation_peak("snowIntensityMax", SNOW_INTENSITY_THRESHOLDS["mid"]),
        precipitation_peak("iceIntensityMax", PRECIP_INTENSITY_THRESHOLDS["mid"]),
        icon,
        week_days,
    )

    # If the icon is None then set the icon
    if c_icon is None:
        if "fog" in icons:
            c_icon = "fog"
        elif "smoke" in icons:
            c_icon = "smoke"
        elif "mist" in icons:
            c_icon = "mist"
        elif "haze" in icons:
            c_icon = "haze"
        elif "dangerous-wind" in icons:
            c_icon = "dangerous-windy"
        elif "wind" in icons:
            c_icon = "wind"
        elif "breezy" in icons:
            c_icon = "breezy"
        else:
            c_icon = most_common(icons)

    # If the none text exists in the precipitation summary then change it to not available
    if None in precipSummary:
        precipSummary = ["for-week", "unavailable"]

    # Only calculate the temperature summary if we have eight days to prevent issues with the time machine
    if len(weekArr) == WEEK_DAYS_PLUS_ONE and all(
        not np.isnan(day["temperatureHigh"]) for day in weekArr
    ):
        tempSummary = calculate_temp_summary(highTemp, lowTemp, weekArr, unitSystem)
        # Combine the two texts together using with
        c_text = ["with", precipSummary, tempSummary]
    else:
        # If there is no precipitation show the no precipitation text instead of no precipitation for the week.
        if precipSummary == ["for-week", "no-precipitation"]:
            precipSummary = ["no-precipitation"]
        c_text = precipSummary

    # If we somehow have a generic precipitation icon we use rain instead
    if c_icon == "precipitation":
        c_icon = PRECIP_TYPES["rain"]
    elif c_icon == PRECIP_TYPES["mixed"] and icon != "pirate":
        c_icon = PRECIP_TYPES["sleet"]

    return c_text, c_icon
