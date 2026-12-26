# %% Script to contain the functions that can be used to generate the weekly text summary of the forecast data for Pirate Weather

import datetime
import math
from itertools import groupby, pairwise, takewhile

import numpy as np

from API.constants.api_const import PRECIP_TYPES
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
    PRECIPITATION_ICONS,
    PRECIPITATION_TEXT_ICONS,
    VISIBILITY_TEXTS,
    WIND_TEXTS,
    calculate_precip_text,
    condition_icon,
    most_common,
)

# Days of a forecast's week, today and the same weekday next week included
FORECAST_DAYS = 8
# Thunderstorms lead the week when at least one in this many precipitation days has them
MIN_THUNDERSTORM_DAYS = 2
# Highs that all fall within this range (°C) are "steady around" their mean
# rather than rising, falling, peaking or valleying.
STEADY_TEMPERATURE_RANGE_C = 2
# A week without precipitation mentions a condition lasting at least this many days
MIN_CONDITION_DAYS = 2

# Summary text keys that state precipitation (strongest intensity first), and the
# hedged ones
PRECIPITATION_TEXTS = tuple(PRECIPITATION_TEXT_ICONS)
POSSIBLE_PRECIPITATION_TEXTS = {f"possible-{text}" for text in PRECIPITATION_TEXTS}
# The ones that can be a trace, unlike stronger, icy or thundery precipitation
LIGHT_PRECIPITATION_TEXTS = {
    f"{level}-{text}"
    for level in INTENSITY_LEVELS[:2]
    for text in ("precipitation", "rain", "snow")
}

# What a day's precipitation type is judged by: the keys of its accumulation and
# peak intensity, the accumulation that counts, and the intensity assumed when no
# day has one (plain "rain" or "snow", neither light nor heavy)
LIQUID = (DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM, PRECIP_INTENSITY_THRESHOLDS["mid"])
SNOW = (DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM, SNOW_INTENSITY_THRESHOLDS["mid"])
MEASURES = {
    PRECIP_TYPES["rain"]: ("liquidAccumulation", "rainIntensityMax", *LIQUID),
    PRECIP_TYPES["snow"]: ("snowAccumulation", "snowIntensityMax", *SNOW),
    PRECIP_TYPES["ice"]: ("iceAccumulation", "iceIntensityMax", *LIQUID),
    PRECIP_TYPES["sleet"]: ("iceAccumulation", "iceIntensityMax", *LIQUID),
}

# Daily icons that stand for the week when its text has no icon, the first one that
# occurs. A dry week without a notable condition only looks for some of them.
NOTABLE_ICONS = ("fog", "smoke", "mist", "haze", "dangerous-wind", "wind", "breezy")
DRY_WEEK_ICONS = ("fog", "dangerous-wind", "wind", "breezy")


def _texts(tree):
    """The translation keys in a summary's text tree, in order."""
    if isinstance(tree, str):
        yield tree
    elif isinstance(tree, list):
        for item in tree:
            yield from _texts(item)


class _WeekDay:
    """A day of the week: its name, its numbers (SI units) and what its own summary
    says about precipitation."""

    def __init__(self, index, name, day):
        self.index = index
        self.name = name
        self.day = day
        self.type = day["precipType"]
        # A missing chance of precipitation is taken as certain
        pop = day["precipProbability"]
        self.pop = DEFAULT_POP if math.isnan(pop) else pop

        texts = list(_texts(day.get("summaryText")))
        self.texts = set(texts)
        # The precipitation the summary states. Its main type comes first; the
        # expected amount after it ("1-3 cm of snow") names a type without its
        # intensity.
        stated = [text for text in texts if text in PRECIPITATION_TEXTS]
        before_amount = takewhile(lambda text: text != "of-expected", texts)
        self.main_text = next((t for t in before_amount if t in stated), None)
        self.has_storms = "thunderstorm" in self.texts or day["icon"] == "thunderstorm"

        # Whether the day is likely to reach the daily accumulation thresholds
        amount_key, _, limit, _ = MEASURES.get(self.type, (None,) * 4)
        reaches_limit = (
            amount_key is not None
            and self.pop >= PRECIP_PROB_THRESHOLD
            and day[amount_key] >= limit
        )
        self.reaches_limit = reaches_limit

        # The day's own summary decides, so the week doesn't name a day whose
        # summary is dry or leave out one that states precipitation. Its 6am-6am
        # window puts rain before 6am on the day before, unlike the midnight
        # totals, and its icon can be the wind's or the fog's. A day that only says
        # "possible" also has to reach the daily accumulation thresholds.
        hedged = self.texts & POSSIBLE_PRECIPITATION_TEXTS
        if self.texts:
            # "Possible flurries and rain" is only possible, though its second type
            # isn't hedged; "light rain, with possible thunderstorms" is certain, as
            # is any day with certain thunderstorms
            states_it = bool(stated) and (
                "thunderstorm" in stated or hedged <= {"possible-thunderstorm"}
            )
            self.is_certain = states_it
        else:  # The day's text generation failed
            states_it = day["icon"] in PRECIPITATION_ICONS
            self.is_certain = True
        self.is_wet = states_it or (reaches_limit and (bool(hedged) or not self.texts))

        # Whether there is too little precipitation to replace a dry week's notable
        # condition: no precipitation icon, under the daily accumulation, and a
        # summary that states at most light rain or snow
        mixed_accum = (
            day["liquidAccumulation"]
            + day["snowAccumulation"] / 10
            + day["iceAccumulation"]
        )
        self.is_trace = not (
            day["icon"] in PRECIPITATION_ICONS
            or reaches_limit
            or (
                self.type == PRECIP_TYPES["mixed"]
                and mixed_accum >= DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM
            )
            or not LIGHT_PRECIPITATION_TEXTS.issuperset(stated)
        )


def _on_days(text, days):
    """
    Says on which days of the week something happens.

    Parameters:
    - text (str | list): What happens.
    - days (list): The _WeekDay entries, in order. Only all days of a forecast are
      "throughout the week": a requested range can be shorter.

    Returns:
    - list: The phrase, e.g. ["during", "light-rain", ["and", "today", "friday"]].
    """
    if len(days) == FORECAST_DAYS:
        return ["for-week", text]
    names = [day.name for day in days]
    # Before a Sunday "tomorrow" is Saturday, when they are next to each other
    if names in (["saturday", "sunday"], ["tomorrow", "sunday"]) and (
        days[1].index == days[0].index + 1
    ):
        return ["over-weekend", text]

    # Describe each run of consecutive days, three or more as "through"
    items = []
    for _, run in groupby(enumerate(days), lambda item: item[1].index - item[0]):
        run_names = [day.name for _, day in run]
        if len(run_names) > 2:
            items.append(["through", run_names[0], run_names[-1]])
        else:
            items.extend(run_names)
    if len(items) == 1:
        return ["during", text, items[0]]
    # Three or more items use "list" rather than nested "and"s ("today through
    # Sunday, Tuesday and Thursday")
    return ["during", text, ["and" if len(items) == 2 else "list", *items]]


def _dry_week_condition(week, icon):
    """
    Describes the most notable condition of a week without precipitation.

    Conditions are read from each day's summary rather than its icon, which in
    the Dark Sky set is "fog" for mist, haze and smoke as well. The one that lasts
    the whole week goes first, then the earliest start, then visibility ahead of
    wind. A week only keeps one, as its temperature sentence follows.

    Parameters:
    - week (list): The _WeekDay entries of the week.
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple | None: (summary, icon) of the condition, or None if no condition
      reaches MIN_CONDITION_DAYS.
    """
    candidates = []
    for texts in (VISIBILITY_TEXTS, WIND_TEXTS):
        days = [day for day in week if not day.texts.isdisjoint(texts)]
        if len(days) >= MIN_CONDITION_DAYS:
            # The most severe text of any day
            seen = set().union(*(day.texts for day in days))
            text = [text for text in texts if text in seen][-1]
            candidates.append((days, text))
    if not candidates:
        return None

    days, text = min(candidates, key=lambda c: (len(c[0]) < len(week), c[0][0].index))
    return _on_days(text, days), condition_icon(text, icon)


def _week_precip_text(days, any_certain, icon):
    """
    The precipitation words and icon for the week's precipitation days.

    Parameters:
    - days (list): The _WeekDay entries with precipitation.
    - any_certain (bool): Whether any of it is more than possible.
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple: (text, icon). The icon is None for precipitation that is only possible,
      the text when nothing says what falls.
    """

    def peak(key, unknown):
        """The highest value of the days, ignoring missing ones, or ``unknown``."""
        values = [day.day.get(key, 0) for day in days]
        return max((v for v in values if not math.isnan(v)), default=unknown)

    # Only possible on every day, so only possible for the week
    max_pop = max(day.pop for day in days) if any_certain else 0

    # Days without a known type ("none") don't make the week mixed; they can be
    # included because their daily icon shows precipitation
    types = {day.type for day in days} - {PRECIP_TYPES["none"]}
    if len(types) > 1:
        # If the types are not the same then use the mixed precipitation text and icon (as is how Dark Sky did it)
        if max_pop < PRECIP_PROB_THRESHOLD:
            return "possible-mixed-precipitation", None
        stated = "mixed-precipitation"
        return stated, PRECIPITATION_TEXT_ICONS[stated][icon == "pirate"]

    precip_type = types.pop() if types else PRECIP_TYPES["none"]
    kinds = [MEASURES[PRECIP_TYPES[kind]] for kind in ("rain", "snow", "ice")]
    rates = [peak(rate_key, unknown) for _, rate_key, _, unknown in kinds]
    text, c_icon = calculate_precip_text(
        precip_type,
        "week",
        *(sum(day.day[amount_key] for day in days) for amount_key, *_ in kinds),
        max_pop,
        icon,
        eff_rain_intensity=rates[0],
        eff_snow_intensity=rates[1],
        eff_ice_intensity=rates[2],
    )
    # Precipitation before 6am is in the day before's summary but not in its
    # midnight totals, and a day can miss the rate of the week's type: take the
    # words from the summaries then
    _, rate_key, *_ = MEASURES.get(precip_type, (None, None))
    if text is None or any(math.isnan(day.day.get(rate_key, 0)) for day in days):
        texts = [day.main_text for day in days if day.main_text]
        if texts:
            stated = min(texts, key=PRECIPITATION_TEXTS.index)
            return stated, PRECIPITATION_TEXT_ICONS[stated][icon == "pirate"]
    return text, c_icon


def _add_week_storms(text, c_icon, days):
    """
    Adds thunderstorms to the week's precipitation words and icon.

    The days' summaries say which days have (certain) thunderstorms. On at least
    1/MIN_THUNDERSTORM_DAYS of the precipitation days they lead the text and take
    the icon; on fewer they follow it as possible thunderstorms.
    """
    num_storm_days = sum(day.has_storms for day in days)
    if num_storm_days == 0 or text == "thunderstorm":
        return text, c_icon
    if num_storm_days >= len(days) / MIN_THUNDERSTORM_DAYS:
        return ["and", "thunderstorm", text], "thunderstorm"
    return ["and", text, "possible-thunderstorm"], c_icon


def _day_icon_for_week(week, notable_icons):
    """The first of ``notable_icons`` that a day has, otherwise the most common one."""
    icons = [day.day["icon"] for day in week]
    found = next((icon for icon in notable_icons if icon in icons), None)
    return found or most_common(icons)


def _precip_summary(week, icon):
    """
    Calculates the weekly precipitation summary.

    Parameters:
    - week (list): The _WeekDay entries of the week.
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple: The summary of the precipitation, or of the most notable condition
      without it, and the icon for the week.
    """
    days = [day for day in week if day.is_wet]
    any_certain = any(day.is_certain for day in days)
    if not days:
        # If no summary mentions precipitation the totals decide alone, but only as
        # possible precipitation
        days = [day for day in week if day.reaches_limit]

    # "Windy throughout the week" rather than "Drizzle on Sunday"
    if not days or all(day.is_trace for day in week):
        condition = _dry_week_condition(week, icon)
        if condition is not None:
            return condition
    if not days:
        summary = ["for-week", "no-precipitation"]
        return summary, _day_icon_for_week(week, DRY_WEEK_ICONS)

    text, c_icon = _week_precip_text(days, any_certain, icon)
    if text is None:
        summary = ["for-week", "unavailable"]
    else:
        text, c_icon = _add_week_storms(text, c_icon, days)
        summary = _on_days(text, days)
    return summary, c_icon or _day_icon_for_week(week, NOTABLE_ICONS)


def _temp_summary(week, unit_system):
    """
    Calculates the temperature summary of a week of FORECAST_DAYS from its highs.

    Parameters:
    - week (list): The _WeekDay entries of the week.
    - unit_system (str): Unit system for display ("us", "si", "ca", "uk")

    Returns:
    - list: A summary of the temperature for the week.
    """
    highs = [day.day["temperatureHigh"] for day in week]
    warmest = highs.index(max(highs))
    coolest = highs.index(min(highs))

    def display(celsius):
        if unit_system == "us":
            return ["fahrenheit", round(celsius * 9 / 5 + 32)]
        return ["celsius", round(celsius)]

    # If the highs hardly change over the week, say they are steady around their mean
    if highs[warmest] - highs[coolest] <= STEADY_TEMPERATURE_RANGE_C:
        return ["temperatures-steady", display(np.mean(highs))]

    # The first two and the last two days count as the start and the end of the week
    starts = (0, 1)
    ends = (FORECAST_DAYS - 2, FORECAST_DAYS - 1)
    if all(a < b for a, b in pairwise(highs)) or (
        warmest in ends and coolest in starts
    ):
        trend, day = "temperatures-rising", warmest
    elif all(a > b for a, b in pairwise(highs)) or (
        warmest in starts and coolest in ends
    ):
        trend, day = "temperatures-falling", coolest
    elif warmest in (*starts, *ends) and 0 < coolest < FORECAST_DAYS - 1:
        trend, day = "temperatures-valleying", coolest
    else:
        trend, day = "temperatures-peaking", warmest
    return [trend, display(highs[day]), week[day].name]


def _day_names(days, zone, relative_day_names):
    """The names of consecutive days: "today", "tomorrow", then weekdays, the last
    one "next-..." as it repeats today's. With ``relative_day_names`` False they all
    are weekdays, "next-..." only when it repeats the first."""
    names = [
        datetime.datetime.fromtimestamp(day["time"], zone).strftime("%A").lower()
        for day in days
    ]
    if relative_day_names:
        names[2:] = [*names[2:-1], *(f"next-{name}" for name in names[2:][-1:])]
        names[:2] = ["today", "tomorrow"][: len(names)]
    elif names[0] in names[1:]:
        names[-1] = f"next-{names[-1]}"
    return names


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
    names = _day_names(weekArr, get_zone(timeZone), relative_day_names)
    week = [
        _WeekDay(index, name, day)
        for index, (name, day) in enumerate(zip(names, weekArr))
    ]
    c_text, c_icon = _precip_summary(week, icon)

    # Only calculate the temperature summary if we have eight days to prevent issues with the time machine
    if len(week) == FORECAST_DAYS and not any(
        math.isnan(day["temperatureHigh"]) for day in weekArr
    ):
        c_text = ["with", c_text, _temp_summary(week, unitSystem)]
    elif c_text == ["for-week", "no-precipitation"]:
        # Without temperatures "No precipitation." rather than "for the week"
        c_text = ["no-precipitation"]

    # If we somehow have a generic precipitation icon we use rain instead. A day
    # whose text failed can have the mixed icon, which Dark Sky doesn't have.
    if c_icon == "precipitation":
        c_icon = PRECIP_TYPES["rain"]
    elif c_icon == PRECIP_TYPES["mixed"] and icon != "pirate":
        c_icon = PRECIP_TYPES["sleet"]
    return c_text, c_icon
