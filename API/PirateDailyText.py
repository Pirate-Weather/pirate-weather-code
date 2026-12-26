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
#   2. Aggregate each period (accumulations, maxima, hours of fog/wind/storms).
#   3. Decide which periods have precipitation, thunderstorms, fog and wind,
#      and the most common cloud cover.
#   4. Build the precipitation/thunderstorm text for the whole window.
#   5. Describe when each condition happens with a time phrase
#      (_get_time_phrase), e.g. ["until", "evening"].
#   6. Keep the one or two most important conditions and give each its own
#      sentence, followed by the expected precipitation amount when it is
#      significant.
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

# Minimum total accumulation (mm) before a precipitation summary is generated.
PRECIP_SUMMARY_MIN_ACCUM_MM = 0.1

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
    - list | None: The time phrase, or None if the condition never happens.
    """
    if not period_indices:
        return None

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


def calculate_period_summary_text(
    period_indices,
    condition_text,
    condition_type,
    all_periods,
    wind_periods,
    vis_periods,
    max_wind_speed,
    icon_set,
    half_day=False,
    overall_cloud_text=None,
    overall_cloud_idx=None,
    for_night=False,
    time_phrase=None,
    partial_day=False,
    vis_text="fog",
):
    """
    Calculates the textual summary for a specific condition (precip, cloud, wind, vis)
    across a set of periods.
    Wind speed is expected in SI units (m/s).

    Wind and fog that happen in exactly the same periods as precipitation or
    cloud are combined into that summary ("rain and windy"), and wind that
    matches the cloud cover is combined with it.

    Parameters:
    - period_indices (list): Indices of the periods with the condition.
    - condition_text (str | list): The text for the condition (e.g., "light-rain", "fog").
    - condition_type (str): The type of condition ("precip", "cloud", "wind", "vis").
    - all_periods (list): The period names of the window.
    - wind_periods (list): Indices of periods with significant wind.
    - vis_periods (list): Indices of periods with fog.
    - max_wind_speed (float): Maximum wind speed across all periods (m/s).
    - icon_set (str): Which icon set to use - Dark Sky or Pirate Weather.
    - half_day (bool): Whether this is a day/night (half-day) summary.
    - overall_cloud_text (str, optional): The overall cloud text, for wind to combine with.
    - overall_cloud_idx (list, optional): The indices of periods with the overall cloud cover.
    - for_night (bool): Describe a condition lasting the whole half-day with
      "for-night" instead of the bare condition (night half-days).
    - time_phrase (list, optional): Use this time phrase instead of the one
      for period_indices (e.g. ["during", P] for precipitation tapering off).
    - partial_day (bool): The window is what is left of today (see _get_time_phrase).
    - vis_text (str): The visibility condition to combine ("fog", "haze", ...).

    Returns:
    - tuple: A tuple containing:
        - summary_text (list | str | None): The summary of the condition.
        - wind_condition_combined (bool): True if wind was combined with this condition.
        - vis_condition_combined (bool): True if visibility was combined with this condition.
    """
    wind_condition_combined = False
    vis_condition_combined = False

    if condition_type in ("precip", "cloud"):
        if wind_periods and period_indices == wind_periods:
            wind_condition_combined = True
            condition_text = [
                "and",
                condition_text,
                calculate_wind_text(max_wind_speed),
            ]
        if vis_periods and period_indices == vis_periods:
            vis_condition_combined = True
            condition_text = ["and", condition_text, vis_text]
    elif (
        condition_type == "wind"
        and overall_cloud_idx
        and period_indices == overall_cloud_idx
    ):
        wind_condition_combined = True
        condition_text = ["and", overall_cloud_text, condition_text]

    if time_phrase is None:
        time_phrase = _get_time_phrase(period_indices, all_periods, partial_day)

    if time_phrase is None:
        summary_text = None
    elif time_phrase in (["for-day"], ["for-rest-of-day"]):
        # Half-day summaries describe the whole half-day with the bare condition
        # (#385), except a night half-day can say "throughout the night"
        if for_night:
            summary_text = ["for-night", condition_text]
        elif half_day:
            summary_text = condition_text
        else:
            summary_text = [time_phrase[0], condition_text]
    else:
        summary_text = _insert_condition_text(time_phrase, condition_text)

    return summary_text, wind_condition_combined, vis_condition_combined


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
    """Keeps what a method of HourColumns returns, for the next window that asks."""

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

    @_kept
    def thunder(self, row):
        """The thunderstorm text of an hour by all available stability indices, None
        without thunderstorms."""
        return calculate_thunderstorm_text(
            self.cape[row],
            pop=self.pop[row],
            lifted_index=self.lifted_index[row],
            cin=self.cin[row],
            vertical_velocity=self.vertical_velocity[row],
            k_index=self.k_index[row],
            dewpoint=self.dew[row],
            temperature=self.temp[row],
        )[0]

    @_kept
    def accum_error(self, row):
        """The accumulation error of an hour as (total, mm), the total being "rain",
        "snow" (as depth) or "ice", or None without error data. Only the error of
        the hour's own precipitation type counts."""
        error_mm = self.error[row]
        total = TOTAL_OF_TYPE.get(self.precip_type[row])
        if total is None or math.isnan(error_mm) or not getattr(self, total)[row] > 0:
            return None
        # Snow as depth; if the temperature is missing, the error directly
        if total == "snow" and not math.isnan(self.temp[row]):
            error_mm = estimate_snow_height(error_mm, self.temp[row], self.wind[row])
        return total, error_mm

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
        local_hours = (np.array(self.time) + seconds) // 3600
        # Parts of the day counted from the epoch
        parts = (local_hours // HOURS_PER_PART).astype(int)
        firsts = np.flatnonzero(np.diff(parts, prepend=parts[0] - 1)).tolist()
        return [
            (row, *divmod(int(parts[row]), len(PARTS_OF_DAY))[::-1]) for row in firsts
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
        foggy = [level for level in pick(self.visibility) if level]
        return PartOfDay(
            num_hours=len(cloud),
            cloud_cover=0.0 if missing else statistics.median(known_cloud),
            cloud_cover_missing=missing,
            # From 0.0, so a missing (NaN) hour never replaces the maximum
            max_wind=max([0.0, *wind]),
            windy_hours=sum(speed >= WIND_THRESHOLDS["light"] for speed in wind),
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

        def pick(values):
            return [values[row] for row in rows]

        accum_rows = [
            row
            for row in rows
            if self.rain[row] > 0 or self.snow[row] > 0 or self.ice[row] > 0
        ]
        # Thunderstorms need likely precipitation
        storms = [
            self.thunder(row)
            for row in accum_rows
            if self.pop[row] >= PRECIP_PROB_THRESHOLD
        ]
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
            max_pop=max([0.0, *[self.pop[row] for row in accum_rows]]),
            storm_hours=len(storms) - storms.count(None),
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
        errors = {}
        for row in range(self.start, self.end):
            hour_error = cols.falls[row] and cols.accum_error(row)
            if hour_error:
                total, error_mm = hour_error
                errors[total] = errors.get(total, 0.0) + error_mm
        freezing_rain = _sequential_sum(cols.freezing_rain[hours])
        is_sleet = _sequential_sum(cols.sleet[hours]) > freezing_rain
        return totals, errors, "medium-sleet" if is_sleet else "medium-freezing-rain"


def _enough_to_mention(amounts, limits):
    """The precipitation types with more than the least amount worth mentioning."""
    return {kind for kind, limit in limits.items() if amounts[kind] > limit}


def _is_possible_text(summary_text):
    """Whether a condition (or an "and" of conditions) is only possible."""
    if isinstance(summary_text, list):
        return any(_is_possible_text(part) for part in summary_text[1:])
    return isinstance(summary_text, str) and summary_text.startswith("possible-")


def _precipitation_severity(precip_text, has_expected_amount):
    """How much the precipitation matters against fog and wind (see
    CONDITION_SEVERITY): least when it is only possible, severe unless it is light
    rain or snow without an amount worth giving."""
    if _is_possible_text(precip_text):
        return 1
    texts = [precip_text]
    while isinstance(texts[0], list):  # ["occasional", ["and", "light-rain", ...]]
        texts = texts[0][1:] + texts[1:]
    is_light = texts[0].startswith(("very-light-", "light-")) and not any(
        text.endswith(("sleet", "freezing-rain")) for text in texts
    )
    return 3 if is_light and not has_expected_amount else SEVERE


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


def _is_tapering_off(spell, hourly_precip_accum):
    """
    Whether a spell of precipitation is tapering off: its hourly amount
    doesn't rise over its last TAPERING_OFF_HOURS hours and ends at no more
    than TAPERING_OFF_END_FRACTION of its peak.
    """
    if len(spell) < TAPERING_OFF_HOURS:
        return False
    amounts = [hourly_precip_accum[i] for i in spell]
    last_amounts = amounts[-TAPERING_OFF_HOURS:]
    return (
        all(later <= earlier for earlier, later in itertools.pairwise(last_amounts))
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
    - list | None: The cloud text, or None if the periods aren't split
      between two neighbouring levels.
    """
    low_level = min(cloud_levels)
    high_level = max(cloud_levels)
    if high_level - low_level != 1 or math.isnan(sum(cloud_covers)):
        return None

    # Raw hours are enough here: a one or two hour spike changes the share by
    # less than a tenth, and smoothing every hour costs time on every request
    hourly_levels = [sky_level(cover) for cover in cloud_covers]
    for level in (low_level, high_level):
        if (
            hourly_levels.count(level)
            >= len(hourly_levels) * GENERALLY_CLOUD_MIN_FRACTION
        ):
            return ["generally", SKY_LEVELS[level][0]]
    return [
        "to",
        SKY_LEVELS[low_level][0],
        SKY_LEVELS[high_level][0],
    ]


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

    # What a part of the day needs more than, to have a type of precipitation
    # mentioned (mm). Half-day summaries are a little stricter.
    limit = (
        HALF_DAY_PRECIP_ACCUM_TEXT_THRESHOLD_MM
        if half_day
        else DAILY_PRECIP_ACCUM_TEXT_THRESHOLD_MM
    )
    limits = {
        "rain": limit,
        "snow": PRECIP_INTENSITY_THRESHOLDS["mid"],
        "sleet": limit,
        "freezing_rain": limit,
    }

    # --- 1. Split the hours into periods and 2. aggregate each period ---
    spans_of_period = hours.parts_of_day(time_zone, mode)
    all_period_names = list(spans_of_period)
    period_stats = [hours.columns.part(spans) for spans in spans_of_period.values()]
    period_precip, min_pop = hours.precipitation(spans_of_period, limits)
    hour_period_idx = [0] * len(hours)
    for idx, spans in enumerate(spans_of_period.values()):
        for start, end in spans:
            for row in range(start, end):
                hour_period_idx[row - hours.start] = idx

    # --- 3. Which periods have each condition, and totals for the whole window ---
    precip_periods = []
    thunderstorm_periods = []
    vis_periods = []
    wind_periods = []

    # Only the types that some period has enough of to be mentioned: a trace of
    # snow must not make "Rain" into "Rain and snow"
    period_accums = [_enough_to_mention(p.amounts, limits) for p in period_precip]
    mentioned_accums = set().union(*period_accums)
    total_rain_accum, total_snow_accum, total_sleet_accum, total_frzrain_accum = (
        sum(p.amounts[kind] for p in period_precip) if kind in mentioned_accums else 0.0
        for kind in ("rain", "snow", "sleet", "freezing_rain")
    )
    (
        overall_max_rain_intensity,
        overall_max_snow_intensity,
        overall_max_ice_intensity,
    ) = map(max, zip(*(p.rates for p in period_precip)))
    overall_max_wind = max(p.max_wind for p in period_stats)
    overall_max_pop = 0.0
    # The strongest visibility text one of the hours in the fog periods has
    overall_visibility_level = 0
    overall_precip_types = []

    for i, (part, precip) in enumerate(zip(period_stats, period_precip)):
        half = part.num_hours / 2
        if period_accums[i]:
            precip_periods.append(i)
            overall_precip_types.extend(precip.types)
            overall_max_pop = max(overall_max_pop, precip.max_pop)
            # Thunderstorms require both precipitation and sufficient atmospheric instability
            if precip.storm_hours >= min(half, SIGNIFICANT_THUNDERSTORM_MAX_HOURS):
                thunderstorm_periods.append(i)

        significant_hours = min(half, SIGNIFICANT_CONDITION_MAX_HOURS)
        if part.windy_hours >= significant_hours:
            wind_periods.append(i)
        # Fog needs calm hours; the hours that count as foggy are already the
        # ones without likely precipitation (see HourColumns), so rain
        # elsewhere in the period doesn't hide it
        if (
            part.max_wind < WIND_THRESHOLDS["light"]
            and part.foggy_hours >= significant_hours
        ):
            vis_periods.append(i)
            overall_visibility_level = max(overall_visibility_level, part.visibility)

    # --- 3b. Overall sky cover ---
    overall_sky_level, overall_cloud_idx = _overall_sky(
        [part.cloud_cover for part in period_stats]
    )
    final_cloud_text = SKY_LEVELS[overall_sky_level][0]

    # --- 4. Precipitation text and icon for the whole window ---
    most_common_overall_precip_type = (
        most_common(overall_precip_types) if overall_precip_types else "none"
    )

    precip_summary_text = None
    precip_icon = None
    secondary_precip_condition = None

    total_precip_accum = (
        total_rain_accum + total_snow_accum + total_sleet_accum + total_frzrain_accum
    )
    # Combined ice accumulation (sleet + freezing rain) used for mixed/threshold checks
    total_ice_accum = total_sleet_accum + total_frzrain_accum

    if overall_max_pop > 0 and total_precip_accum >= PRECIP_SUMMARY_MIN_ACCUM_MM:
        most_common_overall_precip_type, secondary_precip_condition = (
            dominant_precip_type(
                total_rain_accum,
                total_snow_accum,
                total_sleet_accum,
                total_frzrain_accum,
                most_common_overall_precip_type,
                icon_set,
            )
        )

        # Calculate final precipitation text and icon (all in mm)
        precip_summary_text, precip_icon = calculate_precip_text(
            most_common_overall_precip_type,
            "hourly",
            total_rain_accum,
            total_snow_accum,
            total_ice_accum,
            overall_max_pop,
            icon_set,
            isDayTime=is_day_time,
            eff_rain_intensity=overall_max_rain_intensity,
            eff_snow_intensity=overall_max_snow_intensity,
            eff_ice_intensity=overall_max_ice_intensity,
        )

    # Combine primary and secondary precipitation conditions with "and"
    if secondary_precip_condition is not None:
        precip_summary_text = ["and", precip_summary_text, secondary_precip_condition]

    # The expected amount follows the precipitation summary as its own sentence
    # ("Rain throughout the day. 7–16 mm of rain expected."). It replaces the
    # snow-only "parenthetical". A "possible" summary doesn't get one, as an
    # expected amount would contradict it.
    # The amount covers every hour of the window, including those where
    # precipitation is unlikely (see _window_accumulation), but only for the
    # types that fall in the likely hours: unlikely snow must not add "12 cm
    # of snow expected" to "Light rain overnight".
    accumulation_sentence = None
    if precip_summary_text is not None and overall_max_pop >= PRECIP_PROB_THRESHOLD:
        window_totals, window_errors, ice_text = hours.expected_accumulation()
        likely_totals = {
            "rain": total_rain_accum,
            "snow": total_snow_accum,
            "ice": total_ice_accum,
        }
        for kind, likely_total in likely_totals.items():
            if likely_total <= 0:
                window_totals[kind] = 0.0
        accumulation_sentence = _expected_accumulation_sentence(
            window_totals, window_errors, ice_text, unit_system
        )

    # Flags to indicate if a condition is present at all in the forecast block
    has_precip = bool(precip_periods) and precip_summary_text is not None
    has_thunderstorm = bool(thunderstorm_periods)
    has_wind = bool(wind_periods)
    has_vis = bool(vis_periods)

    # --- 4b. Thunderstorm text, replacing the precipitation text when they match ---
    # (otherwise it accompanies the precipitation, see 5b)
    thunderstorm_summary_text = None
    thunderstorm_icon = None
    thunderstorms_match_precip = False
    add_possible_storms = False

    if has_thunderstorm:
        # Certain only when one of the hours is. Scoring the window's strongest
        # value of each index together made storms no single hour forecasts.
        if any(period_precip[i].has_certain_storm for i in thunderstorm_periods):
            thunderstorm_summary_text = thunderstorm_icon = "thunderstorm"
        else:
            thunderstorm_summary_text = "possible-thunderstorm"
        # Thunderstorms in exactly the precipitation periods replace the precipitation
        # text, unless they are only possible and the precipitation is likely:
        # "possible thunderstorms" alone would hedge the rain as well
        if sorted(thunderstorm_periods) == sorted(precip_periods):
            thunderstorms_match_precip = True
            add_possible_storms = (
                has_precip
                and thunderstorm_summary_text == "possible-thunderstorm"
                and not _is_possible_text(precip_summary_text)
            )
            if precip_summary_text and not add_possible_storms:
                precip_summary_text = thunderstorm_summary_text
                if thunderstorm_icon:
                    precip_icon = thunderstorm_icon

    # Fog, mist, haze or smoke text and icon (the Dark Sky set only has fog)
    vis_text = vis_icon = None
    if has_vis:
        vis_text = VISIBILITY_TEXTS[overall_visibility_level - 1]
        vis_icon = condition_icon(vis_text, icon_set)
    wind_icon = (
        condition_icon(calculate_wind_text(overall_max_wind), icon_set)
        if has_wind
        else None
    )

    # --- 5. Time phrase summary for each condition ---
    num_periods = len(period_stats)
    period_summary_text = functools.partial(
        calculate_period_summary_text,
        partial_day=partial_day,
        vis_text=vis_text or "fog",
    )

    # 5a. How the precipitation falls. Precipitation reaching every period
    # only lasts "throughout the day" when each period is wet for at least half
    # its hours, with at most PERIODS_OF_PRECIP_MAX_SPELLS spells. Otherwise
    # one continuous spell that only clips the first or last period is
    # described without those periods, and showers through the day are
    # occasional, periods of, or intermittent precipitation.
    precip_time_phrase = None
    total_hours_precip = sum(precip.wet_hours for precip in period_precip)
    # The hours that count as precipitation, as above
    cols = hours.columns
    counts = [cols.pop[row] >= min_pop for row in range(hours.start, hours.end)]
    wet_spells = _wet_spells(
        [wet and count for wet, count in zip(cols.wet[hours.start : hours.end], counts)]
    )
    hourly_precip_accum = [
        accum if count else 0.0
        for accum, count in zip(cols.precip_accum[hours.start : hours.end], counts)
    ]
    if has_precip and len(precip_periods) == num_periods and wet_spells:

        def is_persistent(idx):
            return (
                period_precip[idx].wet_hours
                >= period_stats[idx].num_hours * PERSISTENT_PRECIP_PERIOD_FRACTION
            )

        def can_trim(idx):
            # Keep a period with thunderstorms that accompany the precipitation,
            # or they would be described in a period the precipitation isn't
            # ("rain from afternoon until night, with thunderstorms in the
            # morning"). Storms that replace the precipitation text are
            # trimmed along with it.
            return not is_persistent(idx) and (
                thunderstorms_match_precip or idx not in thunderstorm_periods
            )

        # Many short breaks also stop it being all-day precipitation, even
        # when every period is half wet (rain every other hour)
        if len(wet_spells) > PERIODS_OF_PRECIP_MAX_SPELLS or not all(
            is_persistent(idx) for idx in precip_periods
        ):
            if len(wet_spells) == 1:
                while len(precip_periods) > 1 and can_trim(precip_periods[0]):
                    precip_periods = precip_periods[1:]
                while len(precip_periods) > 1 and can_trim(precip_periods[-1]):
                    precip_periods = precip_periods[:-1]
            elif _is_possible_text(precip_summary_text):
                # Only possible precipitation isn't described as occasional,
                # periods of or intermittent: "possible occasional rain" hedges
                # twice. It stays possible precipitation for the whole window.
                pass
            elif total_hours_precip < len(hours) * INTERMITTENT_PRECIP_MIN_FRACTION:
                precip_summary_text = ["occasional", precip_summary_text]
            elif len(wet_spells) <= PERIODS_OF_PRECIP_MAX_SPELLS and all(
                len(spell) >= PERIODS_OF_PRECIP_MIN_SPELL_HOURS for spell in wet_spells
            ):
                precip_summary_text = ["periods-of", precip_summary_text]
            else:
                precip_summary_text = ["intermittent", precip_summary_text]

    # Precipitation from the start of the window that ends by weakening is
    # "rain tapering off in the afternoon" rather than "rain until evening".
    # Not when wind or fog shares its periods, which would read "rain tapering
    # off and windy", nor for possible precipitation ("possible light rain
    # tapering off" describes something that may not happen as ending). The
    # spell judged is the last one starting by the end of the precipitation
    # periods, not a later shower too light to be reported.
    ending_spell = None
    if has_precip and not _is_possible_text(precip_summary_text):
        ending_spell = next(
            (
                spell
                for spell in reversed(wet_spells)
                if hour_period_idx[spell[0]] <= precip_periods[-1]
            ),
            None,
        )
    if (
        ending_spell is not None
        and precip_periods == list(range(len(precip_periods)))
        and precip_periods[-1] < num_periods - 1
        and precip_periods not in (wind_periods, vis_periods)
        and _is_tapering_off(ending_spell, hourly_precip_accum)
    ):
        precip_summary_text = ["tapering-off", precip_summary_text]
        precip_time_phrase = ["during", all_period_names[precip_periods[-1]]]

    # Precipitation lasting a whole night half-day is "throughout the night".
    # The window has to reach the overnight period: a slice of the evening
    # alone (e.g. the rest of tonight from 11pm) is not the whole night.
    night_half_day = (
        half_day
        and all_period_names[-1].endswith("night")
        and all(name.endswith(("evening", "night")) for name in all_period_names)
    )

    # 5b. Thunderstorms in only some of the precipitation periods are attached
    # to the precipitation: "Rain, with possible thunderstorms starting in the
    # afternoon." Listing both separately ("Rain throughout the day and
    # thunderstorms in the afternoon") reads awkwardly and can get very long.
    storms_accompany_precip = (
        has_precip and has_thunderstorm and not thunderstorms_match_precip
    )

    precip_only_summary = None
    thunderstorm_only_summary = None
    wind_only_summary = None
    vis_only_summary = None
    # Track which conditions have been "subsumed" by the precipitation summary
    combined_vis_flag = False
    combined_wind_flag = False

    if has_precip:
        # Alongside thunderstorms, all-day precipitation is the bare condition
        # ("Rain, with ..."), as in half-day summaries
        bare_all_day_precip = half_day or (
            storms_accompany_precip and len(precip_periods) == num_periods
        )
        (
            precip_only_summary,
            combined_wind_flag,
            combined_vis_flag,
        ) = period_summary_text(
            precip_periods,
            precip_summary_text,
            "precip",
            all_period_names,
            wind_periods,
            vis_periods,
            overall_max_wind,
            icon_set,
            bare_all_day_precip,
            for_night=night_half_day and not storms_accompany_precip,
            time_phrase=precip_time_phrase,
        )

    if storms_accompany_precip:
        thunderstorm_with_precip, _, _ = period_summary_text(
            thunderstorm_periods,
            thunderstorm_summary_text,
            "precip",
            all_period_names,
            [],
            [],
            overall_max_wind,
            icon_set,
            half_day,
        )
        precip_only_summary = [
            "accompanied-by",
            precip_only_summary,
            thunderstorm_with_precip,
        ]
        # Definite thunderstorms take the icon; possible ones keep the
        # precipitation icon
        if thunderstorm_summary_text == "thunderstorm" and thunderstorm_icon:
            precip_icon = thunderstorm_icon
    elif add_possible_storms:
        # In the same periods, so the time phrase isn't repeated: "Light rain in
        # the afternoon, with possible thunderstorms."
        precip_only_summary = [
            "accompanied-by",
            precip_only_summary,
            thunderstorm_summary_text,
        ]
    elif has_thunderstorm and not has_precip:
        # Without a precipitation summary the thunderstorms stand on their own
        (
            thunderstorm_only_summary,
            combined_wind_flag,
            combined_vis_flag,
        ) = period_summary_text(
            thunderstorm_periods,
            thunderstorm_summary_text,
            "precip",  # Use precip type since thunderstorms have same priority
            all_period_names,
            wind_periods,
            vis_periods,
            overall_max_wind,
            icon_set,
            half_day,
            for_night=night_half_day,
        )

    if has_wind:
        wind_only_summary, _, _ = period_summary_text(
            wind_periods,
            calculate_wind_text(overall_max_wind),
            "wind",
            all_period_names,
            [],
            [],
            overall_max_wind,
            icon_set,
            half_day,
            overall_cloud_text=final_cloud_text,
            overall_cloud_idx=overall_cloud_idx,
        )

    if has_vis:
        vis_only_summary, _, _ = period_summary_text(
            vis_periods,
            vis_text,
            "vis",
            all_period_names,
            [],
            [],
            overall_max_wind,
            icon_set,
            half_day,
        )

    # --- 6. Keep the top 2 conditions and join them ---
    # Priority order (lower number = higher priority):
    # 0: Precipitation and Thunderstorms (same priority)
    # 1: Visibility (Fog)
    # 2: Wind
    # 3: Cloud (fallback)
    candidate_summaries = []

    if precip_only_summary:
        candidate_summaries.append(
            {
                "priority": 0,
                # Certain thunderstorms are severe, also when they only accompany
                # light rain
                "severity": SEVERE
                if thunderstorm_summary_text == "thunderstorm"
                else _precipitation_severity(
                    precip_summary_text, accumulation_sentence is not None
                ),
                "all_day": len(precip_periods) == num_periods,
                "start_idx": precip_periods[0],
                "text": precip_only_summary,
                "icon": precip_icon,
                "accumulation": accumulation_sentence,
            }
        )

    if thunderstorm_only_summary:
        candidate_summaries.append(
            {
                "priority": 0,
                "severity": _precipitation_severity(thunderstorm_summary_text, False),
                "all_day": len(thunderstorm_periods) == num_periods,
                "start_idx": thunderstorm_periods[0],
                "text": thunderstorm_only_summary,
                "icon": thunderstorm_icon,
            }
        )

    # Fog, unless already covered by the precipitation summary
    if has_vis and not combined_vis_flag:
        candidate_summaries.append(
            {
                "priority": 1,
                "severity": CONDITIONS[vis_text].severity,
                "all_day": len(vis_periods) == num_periods,
                "start_idx": vis_periods[0],
                "text": vis_only_summary,
                "icon": vis_icon,
            }
        )

    # Wind, unless already covered by the precipitation summary
    if has_wind and not combined_wind_flag:
        candidate_summaries.append(
            {
                "priority": 2,
                "severity": CONDITIONS[calculate_wind_text(overall_max_wind)].severity,
                "all_day": len(wind_periods) == num_periods,
                "start_idx": wind_periods[0],
                "text": wind_only_summary,
                "icon": wind_icon,
            }
        )

    # Cloud cover as a fallback if no other condition is present. Wind and fog
    # would be candidates themselves, so there is nothing to combine it with.
    if not candidate_summaries:
        cloud_text = final_cloud_text
        cloud_idx = overall_cloud_idx
        # A change over the window ("clearing", "X becoming Y"), otherwise
        # periods split between two neighbouring levels ("generally overcast",
        # "partly cloudy to mostly cloudy") throughout the window
        # Missing hours take their period's cloud cover. A period missing most
        # of its hours is only assumed clear, so it can't show a change.
        cloud_transition = None
        cloud_range = None
        if not any(part.cloud_cover_missing for part in period_stats):
            filled_cloud_covers = [
                period_stats[hour_period_idx[i]].cloud_cover
                if math.isnan(cover)
                else cover
                for i, cover in enumerate(hours.columns.cloud[hours.start : hours.end])
            ]
            cloud_transition = _cloud_transition(filled_cloud_covers, hour_period_idx)
            if cloud_transition is None:
                cloud_range = _cloud_range(
                    [sky_level(part.cloud_cover) for part in period_stats],
                    filled_cloud_covers,
                )
        if cloud_transition is not None:
            cloud_text, cloud_idx = cloud_transition
        elif cloud_range is not None:
            cloud_text = cloud_range
            cloud_idx = list(range(num_periods))

        cloud_full_summary, _, _ = period_summary_text(
            cloud_idx,
            cloud_text,
            "cloud",
            all_period_names,
            wind_periods,
            vis_periods,
            overall_max_wind,
            icon_set,
            half_day,
        )
        candidate_summaries.append(
            {
                "priority": 3,
                "severity": 0,
                "all_day": len(cloud_idx) == num_periods,
                "start_idx": 0,  # Cloud is always "present" from the start of the forecast
                "text": cloud_full_summary,
                "icon": calculate_sky_icon(overall_sky_level, is_day_time, icon_set),
            }
        )

    # Sort candidates: all-day conditions first, then the earliest start, then priority
    candidate_summaries.sort(
        key=lambda x: (not x["all_day"], x["start_idx"], x["priority"])
    )

    # Keep the two that matter most (the earlier one on a tie), or all three when
    # each is severe: picking the earliest left out snow or "very windy" after a
    # breezy morning and a misty afternoon. They stay in time order, and the icon
    # comes from the first one that has an icon.
    num_severe = sum(c["severity"] == SEVERE for c in candidate_summaries)
    kept_summaries = sorted(candidate_summaries, key=lambda c: -c["severity"])
    kept_summaries = kept_summaries[: max(2, num_severe)]
    selected_summaries = [c for c in candidate_summaries if c in kept_summaries]
    current_c_icon = next(
        (summary["icon"] for summary in selected_summaries if summary["icon"]),
        None,
    )

    # Each condition gets its own sentence ("Drizzle until tomorrow afternoon.
    # Breezy from tomorrow morning until tomorrow evening."). Conditions in the
    # same periods were already joined with "and" above ("Rain and windy until
    # afternoon."). The expected amount follows the precipitation sentence.
    sentences = []
    for summary in selected_summaries:
        sentences.append(["sentence", summary["text"]])
        if summary.get("accumulation") is not None:
            sentences.append(["sentence", summary["accumulation"]])

    final_constructed_summary = sentences[-1]
    for sentence in reversed(sentences[:-1]):
        final_constructed_summary = [
            "multiple-sentences",
            sentence,
            final_constructed_summary,
        ]

    # Possible precipitation has no icon in the Dark Sky set. Before falling
    # back to the cloud cover, use the icon of fog/haze/smoke or wind in the
    # window, even when it was joined into the precipitation text ("possible
    # light rain and haze") or wasn't one of the two summaries shown: a hazy
    # day with possible showers shouldn't get a partly-cloudy icon.
    if current_c_icon is None:
        current_c_icon = vis_icon or wind_icon
    if current_c_icon is None:
        current_c_icon = calculate_sky_icon(
            sky_level(
                _sequential_sum(part.cloud_cover for part in period_stats) / num_periods
            ),
            is_day_time,
            icon_set,
        )

    return current_c_icon, final_constructed_summary
