# %% Script to contain the functions that generate the daily, next 24 hour and
# day/night (half-day) text summaries of the forecast data for Pirate Weather.
#
# How a summary is built (calculate_day_text):
#   1. Split the hours into periods:
#        morning    06:00-12:00
#        afternoon  12:00-18:00
#        evening    18:00-24:00
#        night      00:00-06:00 (translated as "overnight")
#      Summary windows normally start at 6am or 6pm, so they cover whole periods:
#        - daily (mode "day"/"daily"): 6am to 6am, morning to night. Today's
#          summary only covers what is left of that window (partial_day=True).
#        - day/night (half_day=True): 6am-6pm (morning, afternoon) or
#          6pm-6am (evening, night)
#        - next 24 hours (mode "hour"): from the current hour, with today-/
#          tomorrow- prefixes, so the first and last periods can be partial
#   2. HourColumns describes every hour and every part of the day once, for all
#      windows that hold it: accumulations, maxima, hours of fog, wind and storms.
#   3. Decide which periods have precipitation (_precipitation_condition, with its
#      thunderstorms), fog and wind, and describe when each happens with a time
#      phrase (_get_time_phrase), e.g. ["until", "evening"]. Without any of them
#      describe the sky (_sky_condition).
#   4. Keep the two or three most serious conditions (_most_serious) and give each
#      its own sentence, followed by the expected precipitation amount when it is
#      significant.
#   5. Take the icon of the first condition that has one.
# What counts as rain, fog, wind or a storm in one hour, the words and the icons are
# in PirateTextHelper, shared with the hourly and weekly summaries.
import bisect
import datetime
import functools
import itertools
import math
import operator
import statistics
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from dateutil import tz

from API.constants.api_const import PRECIP_TYPES
from API.constants.forecast_const import DATA_HOURLY
from API.constants.text_const import (
    DAILY_PRECIP_ACCUM_TEXT_THRESHOLD_MM,
    DEFAULT_POP,
    HALF_DAY_PRECIP_ACCUM_TEXT_THRESHOLD_MM,
    HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    LESS_THAN_TOLERANCE,
    MIST_THRESHOLD_METERS,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    WIND_THRESHOLDS,
)
from API.PirateTextHelper import (
    CONDITIONS,
    SEVERE,
    SKY_LEVELS,
    VISIBILITY_TEXTS,
    calculate_precip_text,
    calculate_sky_icon,
    calculate_thunderstorm_text,
    calculate_vis_text,
    calculate_wind_text,
    condition_icon,
    dominant_precip_type,
    estimate_snow_height,
    most_common,
    sky_level,
)

# The parts of the day, from midnight on, so none crosses midnight.
PARTS_OF_DAY = ("night", "morning", "afternoon", "evening")
HOURS_PER_PART = 6

# Longest windows that are summarised; anything longer is "unavailable".
# The extra hour allows for the day clocks fall back.
MAX_HOURS = 25
MAX_HALF_DAY_HOURS = 13

# Fog is only reported when any likely precipitation is too light to reduce
# visibility itself (mm/h, snow using a 10:1 ratio).
FOG_MAX_LIQUID_INTENSITY = 0.02
FOG_MAX_SNOW_INTENSITY = 0.2

# A condition is significant in a period when it lasts for half of the period,
# capped at this many hours.
SIGNIFICANT_CONDITION_MAX_HOURS = 3
SIGNIFICANT_THUNDERSTORM_MAX_HOURS = 1

# Precipitation that reaches every period is only described as lasting
# "throughout the day" when each period is wet for at least this fraction of
# its hours. One wet hour per period would otherwise read as all-day rain.
PERSISTENT_PRECIP_PERIOD_FRACTION = 0.5
# Below that, precipitation falling in less than this fraction of all hours is
# "occasional"; otherwise a few long spells are "periods of" precipitation and
# anything choppier is "intermittent".
INTERMITTENT_PRECIP_MIN_FRACTION = 1 / 3
PERIODS_OF_PRECIP_MAX_SPELLS = 3
PERIODS_OF_PRECIP_MIN_SPELL_HOURS = 3
# Precipitation that runs from the start of the window is "tapering off" when
# its amount doesn't rise over its last TAPERING_OFF_HOURS hours and the last
# hour has at most TAPERING_OFF_END_FRACTION of the spell's peak hourly amount.
TAPERING_OFF_HOURS = 3
TAPERING_OFF_END_FRACTION = 0.5

# The "of-expected" sentence names one precipitation type. When several fall,
# the first of these that is exceeded is shown (mm; snow as depth): even a little
# freezing rain or sleet is hazardous, then a large amount of snow, then of rain.
# Otherwise the type with the most liquid-equivalent accumulation.
EXPECTED_ACCUM_TYPE_MIN_MM = {"ice": 1, "snow": 50, "rain": 10}
# The sentence is only added once the shown type reaches these amounts (mm).
EXPECTED_ACCUM_SENTENCE_MIN_MM = {
    "rain": 15,
    "ice": 1,
    "snow": 10,
}

MM_PER_INCH = 25.4
MM_PER_CENTIMETER = 10

# Cloud cover transitions (clearing / increasing / becoming).
# HRRR, HRDPS and similar models can spike for an hour or two (100 -> 0 -> 14
# -> 100), so hourly cloud cover is smoothed with a centred rolling median
# that removes spikes of up to two hours but keeps the edge of a real change.
CLOUD_SMOOTHING_HOURS = 5
# A transition needs the cloud level to change by at least this many levels
# (e.g. partly cloudy to overcast) between the start and end of the window.
CLOUD_TRANSITION_MIN_LEVELS = 2
# A change spread over at least this many hours is a trend ("increasing
# clouds", "clearing"); a quicker step change is "X becoming Y".
CLOUD_TREND_MIN_HOURS = 6
# Hour-to-hour movement against the trend (fraction of sky) that is still
# treated as part of a steady trend.
CLOUD_TREND_REVERSAL_TOLERANCE = 0.1
# Periods split between two neighbouring cloud levels are "generally" the more
# common level when it covers at least this fraction of the hours, otherwise
# "X to Y".
GENERALLY_CLOUD_MIN_FRACTION = 0.75


@functools.lru_cache(maxsize=1024)
def get_zone(time_zone):
    """
    Returns the tzinfo for a time zone name.

    zoneinfo converts timestamps several times faster than dateutil, which
    matters as every hour of every summary is converted. Names zoneinfo does
    not recognise fall back to dateutil, as before.
    """
    try:
        return ZoneInfo(time_zone)
    except (ZoneInfoNotFoundError, ValueError):
        return tz.gettz(time_zone)


def _join_with_and(items):
    """Join items as nested "and" phrases: [a, b, c] -> ["and", a, ["and", b, c]]."""
    joined = items[-1]
    for item in reversed(items[:-1]):
        joined = ["and", item, joined]
    return joined


def _get_time_phrase(period_indices, all_periods, partial_day=False):
    """
    Describes when a condition happens, given the periods it occurs in.

    The periods are split into runs of consecutive periods. Each run is then
    described relative to the start and end of the window:

        whole window                       ["for-day"], or ["for-rest-of-day"]
        run from the start and a run to    ["until-starting-again", first dry, first wet again]
        the end (dry in between)
        only single, separate periods      ["during", P] / ["during", ["and", P1, P2]]
                                           / ["during", ["list", P1, P2, P3, ...]]
        otherwise each run is described and the runs are joined with "and":
            run of one period              ["during", P]
            run from the start             ["until", first dry period]
            run to the end                 ["starting", first wet period]
            run in the middle              ["starting-continuing-until", first wet, first dry]

    For example, rain in the morning and afternoon of a daily summary is
    ["until", "evening"]: "rain until evening".

    Parameters:
    - period_indices (list): Sorted indices of the periods with the condition.
    - all_periods (list): The period names of the window, in order.
    - partial_day (bool): The window is what is left of today, so a condition
      filling it lasts "for the rest of the day": the hours before it are not
      looked at, so it can't be "throughout the day".

    Returns:
    - list: The time phrase.
    """
    num_periods = len(all_periods)
    if len(period_indices) == num_periods:
        return ["for-rest-of-day"] if partial_day else ["for-day"]

    # Runs of consecutive periods, e.g. [0, 1, 3] -> [[0, 1], [3]]
    runs = [[period_indices[0]]]
    for idx in period_indices[1:]:
        if idx == runs[-1][-1] + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])

    if len(runs) == 2 and runs[0][0] == 0 and runs[1][-1] == num_periods - 1:
        return [
            "until-starting-again",
            all_periods[runs[0][-1] + 1],
            all_periods[runs[1][0]],
        ]

    if all(len(run) == 1 for run in runs):
        single_periods = [all_periods[run[0]] for run in runs]
        if len(single_periods) > 2:
            # "list" avoids nested "and"s: "this morning, evening and tomorrow morning"
            return ["during", ["list", *single_periods]]
        return ["during", _join_with_and(single_periods)]

    run_phrases = []
    for run in runs:
        first, last = run[0], run[-1]
        if first == last:
            run_phrases.append(["during", all_periods[first]])
        elif first == 0:
            run_phrases.append(["until", all_periods[last + 1]])
        elif last == num_periods - 1:
            run_phrases.append(["starting", all_periods[first]])
        else:
            run_phrases.append(
                ["starting-continuing-until", all_periods[first], all_periods[last + 1]]
            )
    return _join_with_and(run_phrases)


def _insert_condition_text(time_phrase, condition_text):
    """
    Puts the condition text into a time phrase, after the phrase type.

    ["until", "evening"] -> ["until", "light-rain", "evening"]. Phrases joined
    with "and" each get the condition text.
    """
    if time_phrase[0] == "and":
        return [
            "and",
            _insert_condition_text(time_phrase[1], condition_text),
            _insert_condition_text(time_phrase[2], condition_text),
        ]
    return [time_phrase[0], condition_text] + time_phrase[1:]


def _sentence(
    day, condition_text, periods, *, ending=False, bare=False, for_night=False
):
    """
    Says when a condition happens.

    A half-day summary describes the whole half-day with the bare condition (#385),
    except that precipitation lasting a whole night is "throughout the night".

    Parameters:
    - day (_Day): The window.
    - condition_text (str | list): The text for the condition (e.g., "light-rain", "fog").
    - periods (list): Indices of the parts of the day with the condition.
    - ending (bool): Name only the last period, for precipitation tapering off.
    - bare (bool): Use the bare condition for the whole window, as a half day does.
    - for_night (bool): Say "throughout the night" for a whole night half-day.

    Returns:
    - list | str: The summary of the condition.
    """
    if ending:
        return ["during", condition_text, day.names[periods[-1]]]
    time_phrase = _get_time_phrase(periods, day.names, day.partial_day)
    if time_phrase not in (["for-day"], ["for-rest-of-day"]):
        return _insert_condition_text(time_phrase, condition_text)
    # The window has to reach the overnight period: a slice of the evening
    # alone (e.g. the rest of tonight from 11pm) is not the whole night.
    if (
        for_night
        and day.half_day
        and day.names[-1].endswith("night")
        and all(name.endswith(("evening", "night")) for name in day.names)
    ):
        return ["for-night", condition_text]
    if day.half_day or bare:
        return condition_text
    return [time_phrase[0], condition_text]


# The columns of HourColumns: attribute, key of an hour's dict, key in DATA_HOURLY
HOUR_FIELDS = (
    ("cloud", "cloudCover", "cloud"),
    ("wind", "windSpeed", "wind"),
    ("rain_rate", "rainIntensity", "rain_intensity"),
    ("snow_rate", "snowIntensity", "snow_intensity"),
    ("ice_rate", "iceIntensity", "ice_intensity"),
    ("temp", "temperature", "temp"),
    ("dew", "dewPoint", "dew"),
    ("rain", "liquidAccumulation", "rain"),
    ("snow", "snowAccumulation", "snow"),
    ("ice", "iceAccumulation", "ice"),
    ("vis", "visibility", "vis"),
    ("smoke", "smoke", "smoke"),
    ("pop", "precipProbability", "prob"),
    # An intensity error (mm/h), so over one hour a liquid error in mm
    ("error", "precipIntensityError", "error"),
    ("cape", "cape", "cape"),
    ("lifted_index", "liftedIndex", "lifted_index"),
    ("cin", "convectiveInhibition", "convective_inhibition"),
    ("vertical_velocity", "verticalVelocity", "vertical_velocity"),
    ("k_index", "kIndex", "k_index"),
)
# The total of HourColumns an hour of each precipitation type adds its error to
TOTAL_OF_TYPE = {
    PRECIP_TYPES["rain"]: "rain",
    PRECIP_TYPES["snow"]: "snow",
    PRECIP_TYPES["sleet"]: "ice",
    PRECIP_TYPES["ice"]: "ice",
    PRECIP_TYPES["mixed"]: "ice",
}


def _sequential_sum(values):
    """Sum in hour order with plain float additions. Neither np.sum (pairwise) nor
    sum() (compensated since Python 3.12) adds in that order, and a last-bit
    difference can move a rounded amount."""
    return functools.reduce(operator.add, values, 0.0)


class PartOfDay(NamedTuple):
    """What a morning, afternoon, evening or night holds, apart from precipitation."""

    num_hours: int
    # Median rather than mean, so a one or two hour model spike doesn't move the
    # whole part to a different cloud level. 0.0 when most hours are missing.
    cloud_cover: float
    cloud_cover_missing: bool
    max_wind: float
    windy_hours: int
    foggy_hours: int
    # The strongest visibility text of its hours, as 1 + index in VISIBILITY_TEXTS
    visibility: int


class PartPrecipitation(NamedTuple):
    """What falls in a part of the day: accumulations (mm), peak intensities (mm/h),
    and the hours with thunderstorms."""

    amounts: dict
    rates: tuple
    wet_hours: int
    # The type of each hour with an accumulation
    types: list
    max_pop: float
    storm_hours: int
    has_certain_storm: bool


DRY = PartPrecipitation(
    {"rain": 0.0, "snow": 0.0, "sleet": 0.0, "freezing_rain": 0.0},
    (0.0, 0.0, 0.0),
    0,
    [],
    0.0,
    0,
    False,
)


def _kept(method):
    """Keeps what a method of HourColumns returns, for the next window that asks. No
    functools.cache, which would keep every forecast alive."""

    @functools.wraps(method)
    def kept(self, *args):
        key = (method, args)
        if key not in self._results:
            self._results[key] = method(self, *args)
        return self._results[key]

    return kept


class HourColumns:
    """The hourly SI values the daily, half-day and next-24-hour summaries describe,
    one list per field (HOUR_FIELDS) for the whole forecast, and what holds in each
    hour: its visibility text, whether it is wet, its thunderstorm.

    A request summarises up to 25 overlapping windows of the same hours, so what is
    worked out for an hour or a part of the day is kept: a day, its two halves and
    the next 24 hours share it. Built once from the hourly matrix
    (``from_interphour``) or from a list of hour dicts (``from_hours``, used by
    tests and the fallbacks).
    """

    def __init__(self, time, precip_type, fields, mixed_freezing_rain=None):
        """``fields`` holds an array per attribute of HOUR_FIELDS, NaN where missing.
        ``mixed_freezing_rain`` is the freezing-rain part of a mixed GEPS/REPS
        hour's ice; the rest is sleet."""
        self.fields = fields
        for name, values in fields.items():
            setattr(self, name, values.tolist())
        self.time = list(time)
        self.precip_type = list(precip_type)
        # What stands for a missing value. Without a dew point the air is taken as
        # saturated (dew point equal to the temperature).
        pop = np.where(np.isnan(fields["pop"]), DEFAULT_POP, fields["pop"])
        self.pop = pop.tolist()
        dew = np.where(np.isnan(fields["dew"]), fields["temp"], fields["dew"])
        self.dew = dew.tolist()

        rain, snow, ice = fields["rain"], fields["snow"], fields["ice"]
        # Liquid-equivalent precipitation (snow at a 10:1 ratio), and whether
        # an hour has enough precipitation for an hourly icon (all-day
        # precipitation against a few showers)
        self.precip_accum = (rain + ice + snow / 10).tolist()
        self.wet = (
            (rain + ice >= HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM)
            | (snow >= HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM)
        ).tolist()
        # Whether anything falls at all, missing values included
        rates = (fields["rain_rate"], fields["snow_rate"], fields["ice_rate"])
        self.falls = np.any((rain, snow, ice, *rates), axis=0).tolist()
        self.has_accum = ((rain > 0) | (snow > 0) | (ice > 0)).tolist()

        # An hour's ice is sleet or freezing rain; a mixed hour holds both
        types = np.array(self.precip_type, dtype=object)
        if mixed_freezing_rain is None:
            mixed_freezing_rain = np.zeros(len(self.time))
        is_mixed = types == PRECIP_TYPES["mixed"]
        self.freezing_rain = np.where(
            is_mixed,
            mixed_freezing_rain,
            np.where(types == PRECIP_TYPES["ice"], ice, 0.0),
        ).tolist()
        self.sleet = np.where(
            is_mixed,
            ice - mixed_freezing_rain,
            np.where(types == PRECIP_TYPES["sleet"], ice, 0.0),
        ).tolist()

        # Fog needs the precipitation to be too light to reduce visibility
        # itself. Unlikely precipitation (below PRECIP_PROB_THRESHOLD) doesn't
        # count: its intensity is a small ensemble tail, not rain that is
        # lowering the visibility, and counting it hid all-day haze behind
        # possible showers.
        rain_rate, snow_rate, ice_rate = rates
        too_wet_for_fog = (pop >= PRECIP_PROB_THRESHOLD) & (
            (rain_rate > FOG_MAX_LIQUID_INTENSITY)
            | (snow_rate > FOG_MAX_SNOW_INTENSITY)
            | (ice_rate > FOG_MAX_LIQUID_INTENSITY)
        )
        # 0 for clear air, otherwise 1 + the index in VISIBILITY_TEXTS
        self.visibility = [0] * len(self.time)
        hazy = (fields["vis"] < MIST_THRESHOLD_METERS) & ~too_wet_for_fog
        for row in np.flatnonzero(hazy).tolist():
            text = calculate_vis_text(
                self.vis[row],
                self.temp[row],
                self.dew[row],
                self.wind[row],
                self.smoke[row],
            )
            if text:
                self.visibility[row] = 1 + VISIBILITY_TEXTS.index(text)

        # The results of the @_kept methods
        self._results = {}

    @classmethod
    def from_hours(cls, hours):
        """From a list of hour dicts (SI units, as hourList_si)."""
        return cls(
            [hour["time"] for hour in hours],
            [hour["precipType"] for hour in hours],
            {
                name: np.array([hour.get(key, np.nan) for hour in hours], dtype=float)
                for name, key, _ in HOUR_FIELDS
            },
        )

    @classmethod
    def from_interphour(cls, InterPhour, hour_array_grib, precip_types):
        """From the hourly matrix the hourly block built hourList_si from:
        the same values, without going through the dicts."""
        return cls(
            [int(value) for value in hour_array_grib.tolist()],
            precip_types,
            {
                name: np.asarray(InterPhour[:, DATA_HOURLY[column]], dtype=float)
                for name, _, column in HOUR_FIELDS
            },
            np.asarray(InterPhour[:, DATA_HOURLY["mixed_freezing_rain"]], dtype=float),
        )

    def __len__(self):
        return len(self.time)

    def window(self, start, end):
        """The hours [start, end) as one summary window."""
        return HourWindow(self, start, min(end, len(self)))

    @functools.cached_property
    def storms(self):
        """The thunderstorm text of each hour by all available stability indices, None
        without thunderstorms or without likely precipitation, which they need."""
        return [
            calculate_thunderstorm_text(
                self.cape[row],
                pop=self.pop[row],
                lifted_index=self.lifted_index[row],
                cin=self.cin[row],
                vertical_velocity=self.vertical_velocity[row],
                k_index=self.k_index[row],
                dewpoint=self.dew[row],
                temperature=self.temp[row],
            )[0]
            if self.has_accum[row] and self.pop[row] >= PRECIP_PROB_THRESHOLD
            else None
            for row in range(len(self))
        ]

    @functools.cached_property
    def accum_errors(self):
        """The accumulation error (mm) of each hour, 0.0 without one, and which hours
        have one, keyed by the total it belongs to: "rain", "snow" (as depth) or
        "ice". Only the error of the hour's own precipitation type counts."""
        totals = np.array(
            [TOTAL_OF_TYPE.get(precip_type) for precip_type in self.precip_type]
        )
        error, temp = self.fields["error"], self.fields["temp"]
        errors = {}
        for total in ("rain", "snow", "ice"):
            has_error = (totals == total) & (self.fields[total] > 0) & ~np.isnan(error)
            value = error
            if total == "snow" and has_error.any():
                # As depth; if the temperature is missing, the error directly
                depth = estimate_snow_height(error, temp, self.fields["wind"])
                value = np.where(np.isnan(temp), error, depth)
            errors[total] = np.where(has_error, value, 0.0).tolist(), has_error.tolist()
        return errors

    @_kept
    def day_runs(self, time_zone):
        """The parts of the day the forecast runs through in local time, as (first
        hour, index in PARTS_OF_DAY, day number)."""
        zone = get_zone(time_zone)
        ends = (self.time[0], self.time[-1])
        offsets = {datetime.datetime.fromtimestamp(t, zone).utcoffset() for t in ends}
        if len(offsets) > 1:  # the clocks change in between
            offsets = [
                datetime.datetime.fromtimestamp(t, zone).utcoffset() for t in self.time
            ]
        seconds = np.array([offset.total_seconds() for offset in offsets])
        # Parts of the day in local time, counted from the epoch
        parts = (np.array(self.time) + seconds) // (3600 * HOURS_PER_PART)
        firsts = [0, *(np.flatnonzero(parts[1:] != parts[:-1]) + 1).tolist()]
        num_parts = len(PARTS_OF_DAY)
        return [
            (row, int(part) % num_parts, int(part) // num_parts)
            for row, part in zip(firsts, parts[firsts].tolist())
        ]

    @_kept
    def part(self, spans):
        """The PartOfDay of the hours in ``spans``, a tuple of (start, end)."""

        def pick(values):
            return [value for start, end in spans for value in values[start:end]]

        cloud = pick(self.cloud)
        known_cloud = [cover for cover in cloud if not math.isnan(cover)]
        missing = len(known_cloud) * 2 < len(cloud)
        wind = pick(self.wind)
        # From 0.0, so a missing (NaN) hour never replaces the maximum
        max_wind = max([0.0, *wind])
        light_wind = WIND_THRESHOLDS["light"]
        windy = max_wind >= light_wind
        foggy = [level for level in pick(self.visibility) if level]
        return PartOfDay(
            num_hours=len(cloud),
            cloud_cover=0.0 if missing else statistics.median(known_cloud),
            cloud_cover_missing=missing,
            max_wind=max_wind,
            windy_hours=sum(speed >= light_wind for speed in wind) if windy else 0,
            foggy_hours=len(foggy),
            visibility=max(foggy, default=0),
        )

    @_kept
    def part_precipitation(self, spans, min_pop):
        """The PartPrecipitation of the hours in ``spans`` with at least ``min_pop``
        chance of precipitation."""
        rows = [
            row
            for start, end in spans
            for row in range(start, end)
            if self.falls[row] and self.pop[row] >= min_pop
        ]
        if not rows:
            return DRY
        first, end = rows[0], rows[-1] + 1
        is_slice = end - first == len(rows)

        def pick(values):
            return values[first:end] if is_slice else [values[row] for row in rows]

        accum_rows = [row for row in rows if self.has_accum[row]]
        storms = [text for text in pick(self.storms) if text]
        return PartPrecipitation(
            amounts={
                "rain": _sequential_sum(pick(self.rain)),
                "snow": _sequential_sum(pick(self.snow)),
                "sleet": _sequential_sum(pick(self.sleet)),
                "freezing_rain": _sequential_sum(pick(self.freezing_rain)),
            },
            rates=tuple(
                max([0.0, *pick(rate)])
                for rate in (self.rain_rate, self.snow_rate, self.ice_rate)
            ),
            wet_hours=sum(pick(self.wet)),
            types=[self.precip_type[row] for row in accum_rows],
            max_pop=max((self.pop[row] for row in accum_rows), default=0.0),
            storm_hours=len(storms),
            has_certain_storm="thunderstorm" in storms,
        )


class HourWindow:
    """The hours [start, end) of an HourColumns: what calculate_day_text
    summarises."""

    __slots__ = ("columns", "end", "start")

    def __init__(self, columns, start, end):
        self.columns = columns
        self.start = start
        self.end = end

    def __len__(self):
        return max(0, self.end - self.start)

    def parts_of_day(self, time_zone, mode):
        """
        Splits the window into parts of the day.

        In 'hour' mode a name has a today-/tomorrow- prefix. The night after
        today's evening (midnight to 6am on the next calendar day) is still
        "today-night" ("tonight"); a forecast starting during the night calls the
        following night "tomorrow-night".

        Parameters:
        - time_zone (str): The timezone for the current location.
        - mode (str): "daily"/"day" or "hour".

        Returns:
        - dict: The hours of each part as a tuple of (start, end), keyed by its
          name in forecast order (e.g. "morning", "tomorrow-night"). A part only
          has several when the window reaches the same part of the next day.
        """
        runs = self.columns.day_runs(time_zone)
        first = bisect.bisect_right(runs, self.start, key=lambda run: run[0]) - 1
        _, first_part, today = runs[first]
        ends = [run[0] for run in runs[first + 1 :]]
        parts = {}
        for (start, part, day), end in zip(runs[first:], [*ends, self.end]):
            if start >= self.end:
                break
            name = PARTS_OF_DAY[part]
            if mode == "hour":
                is_tonight = name == "night" and PARTS_OF_DAY[first_part] != "night"
                prefix = "today-" if day == today or is_tonight else "tomorrow-"
                name = prefix + name
            span = (max(start, self.start), min(end, self.end))
            parts[name] = (*parts.get(name, ()), span)
        return parts

    def precipitation(self, parts, limits):
        """
        What falls in each part of the day, and the lowest chance of the hours it
        was taken from.

        Precipitation is described from the hours where it is likely (chance at
        least PRECIP_PROB_THRESHOLD), so a model with a long tail of light,
        unlikely precipitation and a short likely spell reads "Light rain
        overnight", not "Light rain throughout the day" with the overnight
        chance. Only when no part has enough likely precipitation (``limits``)
        are the unlikely hours described instead, as "possible" precipitation.
        """
        cols = self.columns

        def falls(min_pop):
            return [cols.part_precipitation(spans, min_pop) for spans in parts.values()]

        likely = falls(PRECIP_PROB_THRESHOLD)
        if any(_enough_to_mention(part.amounts, limits) for part in likely) or not any(
            cols.pop[row] < PRECIP_PROB_THRESHOLD and cols.precip_accum[row] > 0
            for row in range(self.start, self.end)
        ):
            return likely, PRECIP_PROB_THRESHOLD
        return falls(0.0), 0.0

    def expected_accumulation(self):
        """
        Accumulation over every hour of the window, likely or not, for the
        expected-amount sentence: (totals, errors, main kind of ice). Totals and
        errors are keyed by "rain", "snow" (depth) and "ice"; a type without error
        data has no error.

        The summary text only describes the hours where precipitation is likely,
        but the forecast amount is the model's mean, which the unlikely hours
        still add to.
        """
        cols = self.columns
        hours = slice(self.start, self.end)
        totals = {
            "rain": _sequential_sum(cols.rain[hours]),
            "snow": _sequential_sum(cols.snow[hours]),
            "ice": _sequential_sum(cols.ice[hours]),
        }
        errors = {
            total: _sequential_sum(error_mm[hours])
            for total, (error_mm, has_error) in cols.accum_errors.items()
            if any(has_error[hours])
        }
        freezing_rain = _sequential_sum(cols.freezing_rain[hours])
        is_sleet = _sequential_sum(cols.sleet[hours]) > freezing_rain
        return totals, errors, "medium-sleet" if is_sleet else "medium-freezing-rain"


def _enough_to_mention(amounts, limits):
    """The precipitation types with more than the least amount worth mentioning."""
    return {kind for kind, limit in limits.items() if amounts[kind] > limit}


def _wet_spells(hourly_wet):
    """Runs of consecutive wet hours, as lists of hour indices."""
    spells = []
    for i, is_wet in enumerate(hourly_wet):
        if not is_wet:
            continue
        if spells and spells[-1][-1] == i - 1:
            spells[-1].append(i)
        else:
            spells.append([i])
    return spells


def _is_tapering_off(amounts):
    """
    Whether a spell of precipitation is tapering off: its hourly amount
    doesn't rise over its last TAPERING_OFF_HOURS hours and ends at no more
    than TAPERING_OFF_END_FRACTION of its peak.
    """
    last_amounts = amounts[-TAPERING_OFF_HOURS:]
    return (
        len(amounts) >= TAPERING_OFF_HOURS
        and all(later <= earlier for earlier, later in itertools.pairwise(last_amounts))
        and last_amounts[-1] <= max(amounts) * TAPERING_OFF_END_FRACTION
    )


def _accumulation_amount(total_accum, total_error, has_error_data, unit_str):
    """
    Builds the accumulation (or accumulation range) for the summary.

    The error is the summed hourly ensemble standard deviation, and the range
    spans half of it either side. Precipitation totals are skewed (they can't
    fall below zero but can run well above the mean), so only the top of the
    range adds the spread; the bottom divides by the same factor instead:

        low = amount * amount / (amount + spread)

    For a small spread this is the usual amount - spread (19 +/- 2 -> 17-21),
    but a spread as large as the amount gives 9-39 rather than reaching 0.

    The translations only take whole numbers, so amounts are rounded out to
    whole units ("< 1 in" for a few millimetres of rain in US units).

    Parameters:
    - total_accum (float): Total accumulation in mm.
    - total_error (float): Total accumulation error in mm.
    - has_error_data (bool): Whether any hour had error data.
    - unit_str (str): "inches", "centimeters" or "millimeters".

    Returns:
    - list | None: The accumulation text, or None if there is nothing to show.
    """
    mm_per_unit = {
        "inches": MM_PER_INCH,
        "centimeters": MM_PER_CENTIMETER,
        "millimeters": 1,
    }[unit_str]
    accum_display = total_accum / mm_per_unit
    spread_display = total_error / mm_per_unit / 2
    less_than_tolerance = LESS_THAN_TOLERANCE / mm_per_unit

    # A missing hour makes the total or the spread NaN
    if accum_display <= 0 or math.isnan(accum_display):
        return None

    # Without error data (ERA5, etc.) or with a zero spread there is no range
    if not has_error_data or math.isnan(spread_display) or spread_display <= 0.01:
        return [unit_str, math.ceil(accum_display)]

    low_accum = math.floor(accum_display**2 / (accum_display + spread_display))
    max_accum = math.ceil(accum_display + spread_display)

    # Too small to have a whole-unit lower bound: a range from 1 once the top
    # is large enough to be worth it (#510), otherwise "< N"
    if low_accum == 0:
        if max_accum < less_than_tolerance:
            return ["less-than", [unit_str, max_accum]]
        low_accum = 1
    if low_accum == max_accum:
        return [unit_str, max_accum]
    return [unit_str, ["range", low_accum, max_accum]]


def _expected_accumulation_sentence(totals, errors, ice_text, unit_system):
    """
    Builds the "N of <type> expected" sentence for a significant amount of
    precipitation, e.g. ["of-expected", ["millimeters", ["range", 7, 16]], "medium-rain"].

    Parameters:
    - totals (dict): Accumulation (mm) for "rain", "snow" (depth) and "ice".
    - errors (dict): Accumulation error (mm) for the types that have error data.
    - ice_text (str): "medium-sleet" or "medium-freezing-rain".
    - unit_system (str): Unit system for display ("us", "si", "ca", "uk").

    Returns:
    - list | None: The sentence, or None if no type reaches its threshold.
    """
    # Snow is compared as a liquid equivalent using a 10:1 ratio
    most = max(totals, key=lambda t: totals[t] / 10 if t == "snow" else totals[t])
    accum_type = next(
        (t for t, minimum in EXPECTED_ACCUM_TYPE_MIN_MM.items() if totals[t] > minimum),
        most,
    )
    if totals[accum_type] < EXPECTED_ACCUM_SENTENCE_MIN_MM[accum_type]:
        return None

    metric_unit = "centimeters" if accum_type == "snow" else "millimeters"
    amount = _accumulation_amount(
        totals[accum_type],
        errors.get(accum_type, 0.0),
        accum_type in errors,
        "inches" if unit_system == "us" else metric_unit,
    )
    if amount is None:
        return None
    type_text = ice_text if accum_type == "ice" else f"medium-{accum_type}"
    return ["of-expected", amount, type_text]


def _overall_sky(cloud_covers):
    """
    The sky cover that stands for the whole window, from the cloud cover of each
    period: the most common level (the first one on a tie), or the cloudiest
    period when they all differ.

    Returns:
    - tuple: (index in SKY_LEVELS, indices of the periods with it)
    """
    levels = [sky_level(cover) for cover in cloud_covers]
    if len(levels) > 1 and len(set(levels)) == len(levels):
        cloudiest = max(range(len(levels)), key=cloud_covers.__getitem__)
        return levels[cloudiest], [cloudiest]
    common = most_common(levels)
    return common, [idx for idx, level in enumerate(levels) if level == common]


def _smoothed_cloud_cover(cloud_covers, hour_idx):
    """
    Centred rolling median of the hourly cloud cover at one hour
    (CLOUD_SMOOTHING_HOURS wide, narrower at the ends of the window). Removes
    the short spikes some models produce without blurring the edge of a real
    change. The cloud cover must not be missing (NaN).
    """
    half_width = CLOUD_SMOOTHING_HOURS // 2
    return statistics.median(
        cloud_covers[max(0, hour_idx - half_width) : hour_idx + half_width + 1]
    )


def _cloud_transition(cloud_covers, hour_period_idx):
    """
    Describes cloud cover that changes over the window.

    Using the smoothed hourly cloud cover, the cloud level has to change by
    CLOUD_TRANSITION_MIN_LEVELS from the first hour to the last, staying
    within one level of the starting level until the change begins and of the
    new level once it is reached. Then:

        steady change over CLOUD_TREND_MIN_HOURS or more   "increasing" / "clearing"
        quicker step change                               ["becoming", from, to]

    A change that goes back and forth (beyond CLOUD_TREND_REVERSAL_TOLERANCE)
    is not described as a transition. For example, 75% for the morning then
    15%, 13%, 20% from midday is "mostly cloudy becoming mostly clear in the
    afternoon" rather than "clearing".

    Parameters:
    - cloud_covers (list): Hourly cloud cover (0.0 to 1.0) for the window.
    - hour_period_idx (list): The period index of each hour.

    Returns:
    - tuple | None: The cloud condition text and the indices of the periods
      the change happens in, or None if the cloud cover doesn't transition.
    """
    if len(cloud_covers) < CLOUD_TREND_MIN_HOURS or math.isnan(sum(cloud_covers)):
        return None

    # Most windows end near the level they start at, so check the ends before
    # smoothing every hour (this runs for every summary on the request path)
    num_hours = len(cloud_covers)
    start_level = sky_level(_smoothed_cloud_cover(cloud_covers, 0))
    end_level = sky_level(_smoothed_cloud_cover(cloud_covers, num_hours - 1))
    if abs(end_level - start_level) < CLOUD_TRANSITION_MIN_LEVELS:
        return None

    smoothed = [_smoothed_cloud_cover(cloud_covers, i) for i in range(num_hours)]
    levels = [sky_level(cover) for cover in smoothed]
    direction = 1 if end_level > start_level else -1

    # First hour from which the cloud stays near the new level
    settle_hour = len(levels) - 1
    while settle_hour > 0 and abs(levels[settle_hour - 1] - end_level) <= 1:
        settle_hour -= 1
    while levels[settle_hour] != end_level:
        settle_hour += 1

    # Last hour still at the starting level before the change
    leave_hour = max(i for i in range(settle_hour) if levels[i] == start_level)

    if any(abs(level - start_level) > 1 for level in levels[:leave_hour]) or any(
        direction * (smoothed[i + 1] - smoothed[i]) < -CLOUD_TREND_REVERSAL_TOLERANCE
        for i in range(leave_hour, settle_hour)
    ):
        return None

    if settle_hour - leave_hour >= CLOUD_TREND_MIN_HOURS:
        trend_text = "increasing" if direction > 0 else "clearing"
        trend_periods = sorted(set(hour_period_idx[leave_hour + 1 : settle_hour + 1]))
        return trend_text, trend_periods

    becoming_text = [
        "becoming",
        SKY_LEVELS[start_level][0],
        SKY_LEVELS[end_level][0],
    ]
    return becoming_text, [hour_period_idx[settle_hour]]


def _cloud_range(cloud_levels, cloud_covers):
    """
    Describes cloud cover whose periods are split between two neighbouring
    cloud levels: ["generally", level] when one level covers at least
    GENERALLY_CLOUD_MIN_FRACTION of the hours, otherwise
    ["to", lower level, higher level] ("partly cloudy to mostly cloudy").

    Parameters:
    - cloud_levels (list): The cloud level (0-4) of each period.
    - cloud_covers (list): Hourly cloud cover (0.0 to 1.0) for the window.

    Returns:
    - tuple | None: The cloud text and the indices of all periods, or None if the
      periods aren't split between two neighbouring levels.
    """
    low_level = min(cloud_levels)
    high_level = max(cloud_levels)
    if high_level - low_level != 1 or math.isnan(sum(cloud_covers)):
        return None

    # Raw hours are enough here: a one or two hour spike changes the share by
    # less than a tenth, and smoothing every hour costs time on every request
    all_periods = list(range(len(cloud_levels)))
    hourly_levels = [sky_level(cover) for cover in cloud_covers]
    for level in (low_level, high_level):
        if (
            hourly_levels.count(level)
            >= len(hourly_levels) * GENERALLY_CLOUD_MIN_FRACTION
        ):
            return ["generally", SKY_LEVELS[level][0]], all_periods
    return ["to", SKY_LEVELS[low_level][0], SKY_LEVELS[high_level][0]], all_periods


class _Day(NamedTuple):
    """A window to describe, and how: see calculate_day_text."""

    hours: HourWindow
    # The hours of each part of the day (see HourWindow.parts_of_day), its name,
    # and what holds in it
    spans: dict
    names: list
    parts: list
    is_day_time: bool
    icon_set: str
    unit_system: str
    half_day: bool
    partial_day: bool

    def part_of_each_hour(self):
        """The index of the part of the day each hour of the window lies in."""
        part_of_hour = [0] * len(self.hours)
        for idx, spans in enumerate(self.spans.values()):
            for start, end in spans:
                for row in range(start, end):
                    part_of_hour[row - self.hours.start] = idx
        return part_of_hour


class _Condition(NamedTuple):
    """Something the summary can mention."""

    # Indices of the parts of the day it holds in
    periods: list
    sentence: list | str
    icon: str | None
    severity: int
    # The expected amount, as a sentence of its own
    amount: list | None = None


class _Precipitation(NamedTuple):
    """What falls over a window (see _what_falls)."""

    text: str
    # The text of a second type, or None
    second: str | None
    icon: str | None
    amount: list | None
    severity: int


def calculate_day_text(
    hours,
    is_day_time,
    time_zone,
    mode="daily",
    icon_set="darksky",
    unit_system="si",
    half_day=False,
    partial_day=False,
):
    """
    Calculates the daily, next 24-hour or half-day weather summary text.
    All inputs are expected in SI units:
    - Temperature in Celsius
    - Wind speed in m/s
    - Visibility in meters
    - Precipitation in mm/h (intensity) and mm (accumulation)
    Display values are converted based on unit_system.

    Parameters:
    - hours (list | HourWindow): The hourly forecast data (in SI units): a
      list of hour dicts, or a window of the forecast's HourColumns.
    - is_day_time (bool): Whether it's currently daytime.
    - time_zone (str): The timezone for the current location.
    - mode (str, optional): Which mode to run the function in ("daily"/"day" or "hour"). Defaults to "daily".
    - icon_set (str): Which icon set to use - Dark Sky or Pirate Weather
    - unit_system (str): Unit system for display ("us", "si", "ca", "uk")
    - half_day (bool): Summarise a day/night (half-day) window instead of a full day.
    - partial_day (bool): The hours are what is left of today's daily window.

    Returns:
    - tuple: A tuple containing:
        - c_icon (str): The icon representing the period.
        - summary_text (list | str): The textual representation of the period.
    """
    # Return "unavailable" if too much data is provided
    if len(hours) > (MAX_HALF_DAY_HOURS if half_day else MAX_HOURS):
        return "none", ("unavailable" if half_day else ["for-day", "unavailable"])

    # A list of hour dicts (tests, fallbacks) becomes its own window
    if not isinstance(hours, HourWindow):
        hours = HourColumns.from_hours(hours).window(0, len(hours))

    # 1. Split the hours into parts of the day
    spans = hours.parts_of_day(time_zone, mode)
    day = _Day(
        hours,
        spans,
        list(spans),
        [hours.columns.part(part_spans) for part_spans in spans.values()],
        is_day_time,
        icon_set,
        unit_system,
        half_day,
        partial_day,
    )

    # 2. The parts with wind and with fog, and the sky
    wind_periods, wind_text = _windy_periods(day)
    vis_periods, vis_text = _foggy_periods(day)
    sky, sky_periods = _overall_sky([part.cloud_cover for part in day.parts])

    # 3. A sentence for each condition. Wind or fog in exactly the periods of the
    # precipitation joins it ("rain and windy").
    joining = [
        (periods, text)
        for periods, text in ((wind_periods, wind_text), (vis_periods, vis_text))
        if periods
    ]
    conditions = []
    precipitation = _precipitation_condition(day, joining)
    if precipitation:
        conditions.append(precipitation)
        joining = [entry for entry in joining if entry[0] != precipitation.periods]
    for periods, text in reversed(joining):  # fog goes before wind on a tie
        words = text
        if text == wind_text and periods == sky_periods:
            words = ["and", SKY_LEVELS[sky][0], text]
        conditions.append(
            _Condition(
                periods,
                _sentence(day, words, periods),
                condition_icon(text, icon_set),
                CONDITIONS[text].severity,
            )
        )
    if not conditions:
        conditions.append(_sky_condition(day, sky, sky_periods))

    # 4. Keep the ones that matter most
    conditions = _most_serious(conditions, len(day.parts))

    # 5. The icon of the first one that has an icon. Possible precipitation has
    # none in the Dark Sky set. Before falling back to the sky, use the icon of
    # fog/haze/smoke or wind in the window, even when it was joined into the
    # precipitation text ("possible light rain and haze") or wasn't one of the two
    # summaries shown: a hazy day with possible showers shouldn't get a
    # partly-cloudy icon.
    icons = [condition.icon for condition in conditions]
    icons += [condition_icon(text, icon_set) for text in (vis_text, wind_text)]
    c_icon = next(filter(None, icons), None)
    if c_icon is None:
        covers = [part.cloud_cover for part in day.parts]
        average = _sequential_sum(covers) / len(covers)
        c_icon = calculate_sky_icon(sky_level(average), is_day_time, icon_set)

    return c_icon, _join_sentences(conditions)


def _windy_periods(day):
    """The parts of the day with enough breezy hours, and the text for the strongest
    wind of the window (None without such a part)."""
    periods = [
        idx
        for idx, part in enumerate(day.parts)
        if part.windy_hours >= _significant_hours(part, SIGNIFICANT_CONDITION_MAX_HOURS)
    ]
    if not periods:
        return periods, None
    return periods, calculate_wind_text(max(part.max_wind for part in day.parts))


def _foggy_periods(day):
    """The parts of the day with enough hours of fog, mist, haze or smoke, and the
    strongest text one of their hours has. Fog needs calm hours; the hours that
    count as foggy are already the ones without likely precipitation (see
    HourColumns), so rain elsewhere in the part doesn't hide it."""
    periods = [
        idx
        for idx, part in enumerate(day.parts)
        if part.max_wind < WIND_THRESHOLDS["light"]
        and part.foggy_hours
        >= _significant_hours(part, SIGNIFICANT_CONDITION_MAX_HOURS)
    ]
    if not periods:
        return periods, None
    return periods, VISIBILITY_TEXTS[
        max(day.parts[idx].visibility for idx in periods) - 1
    ]


def _significant_hours(part, max_hours):
    """How long a condition has to last in a part of the day to count."""
    return min(part.num_hours / 2, max_hours)


def _precipitation_condition(day, joining):
    """
    The precipitation of the window with its thunderstorms, as one _Condition or
    None. ``joining`` lists the (periods, text) of wind and fog, which join
    precipitation in exactly the same periods.
    """
    # What a part of the day needs more than, to have a type mentioned (mm).
    # Half-day summaries are a little stricter.
    limit = (
        HALF_DAY_PRECIP_ACCUM_TEXT_THRESHOLD_MM
        if day.half_day
        else DAILY_PRECIP_ACCUM_TEXT_THRESHOLD_MM
    )
    limits = {
        "rain": limit,
        "snow": PRECIP_INTENSITY_THRESHOLDS["mid"],
        "sleet": limit,
        "freezing_rain": limit,
    }
    falls, min_pop = day.hours.precipitation(day.spans, limits)
    mentioned = [_enough_to_mention(part.amounts, limits) for part in falls]
    periods = [idx for idx, kinds in enumerate(mentioned) if kinds]
    if not periods:
        return None

    # Thunderstorms require both precipitation and sufficient atmospheric
    # instability. They are certain only when one of the hours is.
    storm_periods = [
        idx
        for idx in periods
        if falls[idx].storm_hours
        >= _significant_hours(day.parts[idx], SIGNIFICANT_THUNDERSTORM_MAX_HOURS)
    ]
    certain_storm = any(falls[idx].has_certain_storm for idx in storm_periods)
    storm_text = "thunderstorm" if certain_storm else "possible-thunderstorm"
    storm_icon = "thunderstorm" if certain_storm else None

    rain = _what_falls(day, falls, periods, set().union(*mentioned))
    if rain is None:
        if not storm_periods:
            return None
        # Without precipitation text (a missing amount) the storms stand alone
        text = _join_same_periods(storm_text, storm_periods, joining)
        return _Condition(
            storm_periods,
            _sentence(day, text, storm_periods, for_night=True),
            storm_icon,
            SEVERE if certain_storm else 1,
        )

    text = ["and", rain.text, rain.second] if rain.second else rain.text
    hedged = rain.text.startswith("possible-")
    storms_match = storm_periods == periods
    # Thunderstorms in exactly the precipitation periods replace the precipitation
    # text, unless they are only possible and the precipitation is likely:
    # "possible thunderstorms" alone would hedge the rain as well
    storms_replace = storms_match and (certain_storm or hedged)
    if storms_replace:
        text, hedged = storm_text, not certain_storm

    # Keep a period with thunderstorms that accompany the precipitation, or they
    # would be described in a period the precipitation isn't ("rain from afternoon
    # until night, with thunderstorms in the morning"). Storms that replace the
    # precipitation text are trimmed along with it.
    periods, manner = _how_it_falls(
        day,
        falls,
        min_pop,
        periods,
        keep=[] if storms_match else storm_periods,
        hedged=hedged,
        joining=joining,
    )
    if manner:
        text = [manner, text]
    text = _join_same_periods(text, periods, joining)

    # Thunderstorms in only some of the precipitation periods are attached to it:
    # "Rain, with possible thunderstorms starting in the afternoon." Listing both
    # separately ("Rain throughout the day and thunderstorms in the afternoon")
    # reads awkwardly and can get very long. Alongside them, all-day precipitation
    # is the bare condition ("Rain, with ..."), as in half-day summaries.
    accompanied = bool(storm_periods) and not storms_match
    sentence = _sentence(
        day,
        text,
        periods,
        ending=manner == "tapering-off",
        bare=accompanied,
        for_night=not accompanied,
    )
    if accompanied:
        storms = _sentence(day, storm_text, storm_periods)
        sentence = ["accompanied-by", sentence, storms]
    elif storm_periods and not storms_replace:
        # In the same periods, so the time phrase isn't repeated: "Light rain in
        # the afternoon, with possible thunderstorms."
        sentence = ["accompanied-by", sentence, storm_text]
    # Certain thunderstorms take the icon and are severe, also when they only
    # accompany light rain
    return _Condition(
        periods,
        sentence,
        storm_icon or rain.icon,
        SEVERE if certain_storm else rain.severity,
        rain.amount,
    )


def _join_same_periods(text, periods, joining):
    """Adds the wind and fog that happen in exactly the same periods: "rain and windy"."""
    for other_periods, other_text in joining:
        if other_periods == periods:
            text = ["and", text, other_text]
    return text


def _what_falls(day, falls, periods, mentioned):
    """
    The precipitation of the whole window: its main type and a second one, the icon
    and the expected amount.

    Parameters:
    - falls (list): The PartPrecipitation of each part of the day.
    - periods (list): Indices of the parts with enough of it.
    - mentioned (set): The types some part has enough of: a trace of snow must not
      make "Rain" into "Rain and snow".

    Returns:
    - _Precipitation | None: None when the amount is missing, or every hour with
      precipitation has a chance of 0.
    """
    rain, snow, sleet, freezing_rain = (
        sum(part.amounts[kind] for part in falls) if kind in mentioned else 0.0
        for kind in ("rain", "snow", "sleet", "freezing_rain")
    )
    ice = sleet + freezing_rain
    max_pop = max(falls[idx].max_pop for idx in periods)
    if not (max_pop > 0 and rain + snow + sleet + freezing_rain > 0):
        return None

    main_type, second = dominant_precip_type(
        rain,
        snow,
        sleet,
        freezing_rain,
        most_common([hour_type for idx in periods for hour_type in falls[idx].types]),
        day.icon_set,
    )
    rain_rate, snow_rate, ice_rate = (
        max(rates) for rates in zip(*(part.rates for part in falls))
    )
    text, icon = calculate_precip_text(
        main_type,
        "hourly",
        rain,
        snow,
        ice,
        max_pop,
        day.icon_set,
        isDayTime=day.is_day_time,
        eff_rain_intensity=rain_rate,
        eff_snow_intensity=snow_rate,
        eff_ice_intensity=ice_rate,
    )

    # The expected amount follows the summary as its own sentence ("Rain throughout
    # the day. 7–16 mm of rain expected."). A "possible" summary doesn't get one, as
    # an expected amount would contradict it. The amount covers every hour of the
    # window, but only for the types that fall in the likely hours: unlikely snow
    # must not add "12 cm of snow expected" to "Light rain overnight".
    amount = None
    if max_pop >= PRECIP_PROB_THRESHOLD:
        totals, errors, ice_text = day.hours.expected_accumulation()
        for kind, likely_total in (("rain", rain), ("snow", snow), ("ice", ice)):
            if likely_total <= 0:
                totals[kind] = 0.0
        amount = _expected_accumulation_sentence(
            totals, errors, ice_text, day.unit_system
        )

    # How much it matters against fog and wind (see CONDITIONS): least when it is
    # only possible, severe unless it is light rain or snow without an amount worth
    # giving
    is_icy = any(kind in f"{text} {second}" for kind in ("sleet", "freezing-rain"))
    if text.startswith("possible-"):
        severity = 1
    elif text.startswith(("very-light-", "light-")) and not is_icy and not amount:
        severity = 3
    else:
        severity = SEVERE
    return _Precipitation(text, second, icon, amount, severity)


def _how_it_falls(day, falls, min_pop, periods, *, keep, hedged, joining):
    """
    How precipitation is spread over its periods.

    Precipitation reaching every period only lasts "throughout the day" when each
    period is wet for at least half its hours, with at most
    PERIODS_OF_PRECIP_MAX_SPELLS spells. Otherwise one continuous spell that only
    clips the first or last period is described without those periods, and showers
    through the day are occasional, periods of, or intermittent precipitation. Only
    possible precipitation isn't: "possible occasional rain" hedges twice.

    Precipitation from the start of the window that ends by weakening is "rain
    tapering off in the afternoon" rather than "rain until evening". Not when wind
    or fog shares its periods, which would read "rain tapering off and windy", nor
    for possible precipitation ("possible light rain tapering off" describes
    something that may not happen as ending).

    Parameters:
    - falls (list), min_pop (float): See HourWindow.precipitation.
    - periods (list): Indices of the periods with precipitation.
    - keep (list): Periods that can't be left out.
    - hedged (bool): Whether the precipitation is only possible.
    - joining (list): The (periods, text) of wind and fog.

    Returns:
    - tuple: The periods to describe, and "occasional", "periods-of",
      "intermittent", "tapering-off" or None.
    """
    hours = day.hours
    cols = hours.columns
    # The accumulation of the wet hours that count, by hour of the window
    counts = [cols.pop[row] >= min_pop for row in range(hours.start, hours.end)]
    is_wet = map(operator.and_, counts, cols.wet[hours.start : hours.end])
    wet_spells = _wet_spells(is_wet)

    def is_persistent(idx):
        return (
            falls[idx].wet_hours
            >= day.parts[idx].num_hours * PERSISTENT_PRECIP_PERIOD_FRACTION
        )

    def can_trim(idx):
        return len(periods) > 1 and idx not in keep and not is_persistent(idx)

    if len(periods) == len(day.parts) and wet_spells:
        # Many short breaks also stop it being all-day precipitation, even
        # when every period is half wet (rain every other hour)
        few_spells = len(wet_spells) <= PERIODS_OF_PRECIP_MAX_SPELLS
        if few_spells and all(map(is_persistent, periods)):
            return periods, None
        if len(wet_spells) > 1:
            if hedged:
                return periods, None
            wet_hours = sum(part.wet_hours for part in falls)
            if wet_hours < len(hours) * INTERMITTENT_PRECIP_MIN_FRACTION:
                return periods, "occasional"
            shortest = min(map(len, wet_spells))
            if few_spells and shortest >= PERIODS_OF_PRECIP_MIN_SPELL_HOURS:
                return periods, "periods-of"
            return periods, "intermittent"
        while can_trim(periods[0]):
            periods = periods[1:]
        while can_trim(periods[-1]):
            periods = periods[:-1]

    if (
        hedged
        or len(periods) == len(day.parts)
        or periods != list(range(len(periods)))
        or any(periods == other_periods for other_periods, _ in joining)
    ):
        return periods, None
    # The spell judged is the last one starting by the end of the precipitation
    # periods, not a later shower too light to be reported
    part_of_hour = day.part_of_each_hour()
    spells = [spell for spell in wet_spells if part_of_hour[spell[0]] <= periods[-1]]
    accums = [
        accum if count else 0.0
        for accum, count in zip(cols.precip_accum[hours.start : hours.end], counts)
    ]
    if spells and _is_tapering_off([accums[idx] for idx in spells[-1]]):
        return periods, "tapering-off"
    return periods, None


def _sky_condition(day, level, periods):
    """
    The sky cover, for a window with nothing else to say: a change over the window
    ("clearing", "X becoming Y"), otherwise periods split between two neighbouring
    levels ("generally overcast", "partly cloudy to mostly cloudy"), otherwise the
    overall level (see _overall_sky).
    """
    text = SKY_LEVELS[level][0]
    # A period missing most of its hours is only assumed clear, so it can't show a
    # change. Other missing hours take their period's cloud cover.
    if not any(part.cloud_cover_missing for part in day.parts):
        hours = day.hours
        part_of_hour = day.part_of_each_hour()
        cloud_covers = [
            day.parts[part].cloud_cover if math.isnan(cover) else cover
            for cover, part in zip(
                hours.columns.cloud[hours.start : hours.end], part_of_hour
            )
        ]
        levels = [sky_level(part.cloud_cover) for part in day.parts]
        text, periods = (
            _cloud_transition(cloud_covers, part_of_hour)
            or _cloud_range(levels, cloud_covers)
            or (text, periods)
        )
    icon = calculate_sky_icon(level, day.is_day_time, day.icon_set)
    return _Condition(periods, _sentence(day, text, periods), icon, 0)


def _most_serious(conditions, num_periods):
    """
    The two conditions that matter most (the earlier one on a tie), or all three
    when each is severe: picking the earliest left out snow or "very windy" after a
    breezy morning and a misty afternoon. They stay in order: all-day conditions
    first, then the earliest start.
    """
    conditions.sort(key=lambda c: (len(c.periods) < num_periods, c.periods[0]))
    num_severe = sum(c.severity == SEVERE for c in conditions)
    kept = sorted(conditions, key=lambda c: -c.severity)[: max(2, num_severe)]
    return [condition for condition in conditions if condition in kept]


def _join_sentences(conditions):
    """Each condition gets its own sentence ("Drizzle until tomorrow afternoon.
    Breezy from tomorrow morning until tomorrow evening."), the precipitation
    followed by the expected amount."""
    sentences = []
    for condition in conditions:
        sentences.append(["sentence", condition.sentence])
        if condition.amount:
            sentences.append(["sentence", condition.amount])
    joined = sentences.pop()
    while sentences:
        joined = ["multiple-sentences", sentences.pop(), joined]
    return joined
