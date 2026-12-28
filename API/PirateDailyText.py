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
#   2. HourColumns works out once, for all windows that hold it, what every hour and
#      every part of the day has: amounts, fog, wind and thunderstorms.
#   3. Find what could be said: fog and wind (_wind_and_fog), and precipitation with its
#      thunderstorms and amount (_precipitation).
#   4. Choose what is said (PirateConditions.choose_sentences) and say when it happens
#      (_sentence), e.g. ["until", "evening"]. Without anything to say describe the sky
#      (_describe_sky).
#   5. Take the icon of the most serious thing said.
import bisect
import datetime
import functools
import itertools
import math
import operator
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from dateutil import tz

from API.constants.api_const import PRECIP_TYPES
from API.constants.forecast_const import DATA_HOURLY
from API.constants.text_const import (
    CLOUD_SMOOTHING_HOURS,
    CLOUD_TRANSITION_MIN_LEVELS,
    CLOUD_TREND_MIN_HOURS,
    CLOUD_TREND_REVERSAL_TOLERANCE,
    CONDITION_MIN_HOURS,
    DAILY_PRECIP_ACCUM_TEXT_THRESHOLD_MM,
    DEFAULT_POP,
    EXPECTED_ACCUM_MIN_SPREAD,
    EXPECTED_ACCUM_SENTENCE_MIN_MM,
    EXPECTED_ACCUM_TYPE_MIN_MM,
    GENERALLY_CLOUD_MIN_FRACTION,
    HALF_DAY_PRECIP_ACCUM_TEXT_THRESHOLD_MM,
    HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    INTERMITTENT_PRECIP_MIN_FRACTION,
    LESS_THAN_TOLERANCE,
    MAX_HALF_DAY_HOURS,
    MAX_HOURS,
    MILDER_CONDITION_MIN_SHARE,
    MIST_THRESHOLD_METERS,
    MM_PER_CENTIMETER,
    MM_PER_INCH,
    PERIODS_OF_PRECIP_MAX_SPELLS,
    PERIODS_OF_PRECIP_MIN_SPELL_HOURS,
    PERSISTENT_PRECIP_PERIOD_FRACTION,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    SNOW_INTENSITY_THRESHOLDS,
    SNOW_TO_LIQUID_RATIO,
    TAPERING_OFF_END_FRACTION,
    TAPERING_OFF_HOURS,
    VERY_WINDY_DAY_MIN_PARTS,
)
from API.PirateConditions import (
    BACKGROUND,
    ICY_TEXTS,
    MILD,
    SERIOUSNESS,
    SEVERE,
    SKY_TEXTS,
    VISIBILITY_TEXTS,
    WIND_TEXTS,
    Condition,
    choose_sentences,
    icon_of,
    is_covered_by_storm,
    is_dense_fog,
    is_too_wet_for_fog,
    join_sentences,
    join_with_and,
    most_serious_icon,
    sky_level,
    visibility_scales,
    visibility_text,
    wind_text,
    with_mild_visibility_behind,
)
from API.PirateTextHelper import (
    calculate_precip_text,
    calculate_thunderstorm_text,
    dominant_precip_type,
    estimate_snow_height,
    fill_missing,
    most_common,
)

# The parts of the day, from midnight on, so none crosses midnight.
PARTS_OF_DAY = ("night", "morning", "afternoon", "evening")
HOURS_PER_PART = 6
SECONDS_PER_HOUR = 3600

# %% The hours of a forecast, and what holds in each part of the day


# The columns of HourColumns: attribute, key of an hour's dict, key in DATA_HOURLY
HOUR_FIELDS = (
    ("cloud", "cloudCover", "cloud"),
    ("wind", "windSpeed", "wind"),
    ("gust", "windGust", "gust"),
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


def _sequential_sum(values):
    """Sum in hour order with plain float additions. Neither np.sum (pairwise) nor
    sum() (compensated since Python 3.12) adds in that order, and a last-bit
    difference can move a rounded amount."""
    return functools.reduce(operator.add, values, 0.0)


def _median(values):
    """statistics.median, several times faster on the handful of values used here."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _strongest_that_lasts(texts, mild_to_severe, one_hour_is_enough):
    """The strongest of the texts of a part of the day's hours (None for hours without),
    or None when fewer than CONDITION_MIN_HOURS or half of a shorter part have one."""
    found = [text for text in texts if text]
    if not found:
        return None
    min_hours = min(CONDITION_MIN_HOURS, len(texts) / 2)
    if len(found) < min_hours and not one_hour_is_enough:
        return None
    return max(found, key=mild_to_severe.index)


def _lasting_visibility(texts, has_dense_fog):
    """What lasts in a part of the day of its hours' fog, smoke, mist and haze (None for
    hours without): the strongest of each of visibility_scales."""
    if not any(texts):
        return ()
    lasting = []
    for scale in visibility_scales(texts):
        text = _strongest_that_lasts(
            [text if text in scale else None for text in texts],
            scale,
            one_hour_is_enough=has_dense_fog and "fog" in scale,
        )
        if text:
            lasting.append(text)
    if not lasting:
        # Two hours of fog and two of haze: only together they are long enough
        text = _strongest_that_lasts(texts, VISIBILITY_TEXTS, one_hour_is_enough=False)
        return (text,) if text else ()
    # Mist or haze beside fog or smoke in the same part goes without saying
    serious = [text for text in lasting if SERIOUSNESS[text] > MILD]
    return tuple(serious or lasting)


class PartOfDay(NamedTuple):
    """What a morning, afternoon, evening or night holds, apart from precipitation.
    Worked out once and shared by a day, its two halves and the next 24 hours."""

    num_hours: int
    # Median rather than mean, so a one or two hour model spike doesn't move the
    # whole part to a different cloud level. 0.0 when most hours are missing.
    cloud_cover: float
    cloud_cover_missing: bool
    # The fog, smoke, mist or haze that lasts: fog and smoke can both
    visibility_texts: tuple
    # The strongest wind, None where it doesn't last
    wind_text: str | None


class PartPrecipitation(NamedTuple):
    """What falls in a part of the day, over its hours with enough chance of it."""

    # Accumulation of each kind (mm; snow as depth)
    amounts: dict
    # Peak intensity of rain, snow and ice (mm/h)
    rates: tuple
    wet_hours: int
    # The type of each hour with an accumulation
    types: list
    max_pop: float
    # The thunderstorm text of the hours that have one
    storms: list


DRY = PartPrecipitation(
    amounts={"rain": 0.0, "snow": 0.0, "sleet": 0.0, "freezing_rain": 0.0},
    rates=(0.0, 0.0, 0.0),
    wet_hours=0,
    types=[],
    max_pop=0.0,
    storms=[],
)


class HourColumns:
    """The hourly SI values the daily, half-day and next-24-hour summaries describe,
    one list per field (HOUR_FIELDS) for the whole forecast, and what holds in each
    hour: how windy and foggy it is, whether it is wet, its thunderstorm.

    A request summarises up to 25 overlapping windows of the same hours, so what is
    worked out for an hour or a part of the day is kept: a day, its two halves and
    the next 24 hours share it. Built once from the hourly matrix
    (``from_interphour``) or from a list of hour dicts (``from_hours``, used by
    tests and the fallbacks).
    """

    def __init__(self, time, precip_type, fields, mixed_freezing_rain=None):
        """``fields`` holds an array per name of HOUR_FIELDS, NaN where missing.
        ``mixed_freezing_rain`` is the freezing-rain part of a mixed GEPS/REPS
        hour's ice; the rest is sleet."""
        # One missing amount mustn't lose the rain of the whole day: it counts as
        # none, and a missing intensity as what falls in the hour
        for amount in ("rain", "snow", "ice"):
            fields[amount] = fill_missing(fields[amount], 0.0)
            rate = f"{amount}_rate"
            fields[rate] = fill_missing(fields[rate], fields[amount])
        self.fields = fields
        self.time = list(time)
        self.precip_type = list(precip_type)
        self.cloud = fields["cloud"].tolist()
        self.temp = fields["temp"].tolist()
        self.rain = fields["rain"].tolist()
        self.snow = fields["snow"].tolist()
        self.ice = fields["ice"].tolist()
        self.rain_rate = fields["rain_rate"].tolist()
        self.snow_rate = fields["snow_rate"].tolist()
        self.ice_rate = fields["ice_rate"].tolist()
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
        self.precip_accum = (rain + ice + snow / SNOW_TO_LIQUID_RATIO).tolist()
        self.wet = (
            (rain + ice >= HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM)
            | (snow >= HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM)
        ).tolist()
        # Whether anything falls at all
        rates = (fields["rain_rate"], fields["snow_rate"], fields["ice_rate"])
        self.falls = (sum((*rates, rain, snow, ice)) != 0).tolist()
        self.has_accum = ((rain > 0) | (snow > 0) | (ice > 0)).tolist()

        # An hour's ice is sleet or freezing rain; a mixed hour holds both
        self.freezing_rain = self.sleet = [0.0] * len(self.time)
        if ice.any():
            types = np.array(self.precip_type, dtype=object)
            if mixed_freezing_rain is None:
                mixed_freezing_rain = np.zeros(len(self.time))
            freezing_part = fill_missing(mixed_freezing_rain, 0.0)
            is_mixed = types == PRECIP_TYPES["mixed"]
            self.freezing_rain = np.where(
                is_mixed,
                freezing_part,
                np.where(types == PRECIP_TYPES["ice"], ice, 0.0),
            ).tolist()
            self.sleet = np.where(
                is_mixed,
                ice - freezing_part,
                np.where(types == PRECIP_TYPES["sleet"], ice, 0.0),
            ).tolist()

        # Fog, smoke, mist or haze, and wind, of each hour
        visibility = fields["vis"].tolist()
        wind = fields["wind"].tolist()
        self.visibility_texts = [None] * len(self.time)
        self.dense_fog = [False] * len(self.time)
        for row in np.flatnonzero(fields["vis"] < MIST_THRESHOLD_METERS).tolist():
            text = visibility_text(
                visibility[row],
                self.temp[row],
                self.dew[row],
                wind[row],
                fields["smoke"][row],
            )
            if text and not is_too_wet_for_fog(
                self.rain_rate[row],
                self.snow_rate[row],
                self.ice_rate[row],
                self.pop[row],
            ):
                self.visibility_texts[row] = text
                self.dense_fog[row] = is_dense_fog(text, visibility[row])
        self.wind_texts = [
            wind_text(speed, gust) for speed, gust in zip(wind, fields["gust"].tolist())
        ]

        # What was already worked out for another window (see day_runs, part and
        # part_precipitation)
        self._runs = {}
        self._parts = {}
        self._part_precipitation = {}

    @classmethod
    def from_hours(cls, hours):
        """From a list of hour dicts (SI units, as hourList_si)."""
        keys = [key for _, key, _ in HOUR_FIELDS]
        missing = np.nan
        by_hour = [[hour.get(key, missing) for key in keys] for hour in hours]
        # Copied so that each field lies in one piece, which reads faster
        by_field = np.array(by_hour, dtype=float).T.copy()
        return cls(
            [hour["time"] for hour in hours],
            [hour["precipType"] for hour in hours],
            {name: values for (name, _, _), values in zip(HOUR_FIELDS, by_field)},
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
        cape, lifted_index, cin, vertical_velocity, k_index = (
            self.fields[name].tolist()
            for name in ("cape", "lifted_index", "cin", "vertical_velocity", "k_index")
        )
        storms = [None] * len(self)
        for row, has_accum in enumerate(self.has_accum):
            if has_accum and self.pop[row] >= PRECIP_PROB_THRESHOLD:
                storms[row] = calculate_thunderstorm_text(
                    cape[row],
                    pop=self.pop[row],
                    lifted_index=lifted_index[row],
                    cin=cin[row],
                    vertical_velocity=vertical_velocity[row],
                    k_index=k_index[row],
                    dewpoint=self.dew[row],
                    temperature=self.temp[row],
                )
        return storms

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

    def day_runs(self, time_zone):
        """The parts of the day the forecast runs through in local time, as (first
        hour, index in PARTS_OF_DAY, day number)."""
        if time_zone in self._runs:
            return self._runs[time_zone]
        zone = get_zone(time_zone)
        ends = (self.time[0], self.time[-1])
        offsets = {
            datetime.datetime.fromtimestamp(end, zone).utcoffset() for end in ends
        }
        if len(offsets) > 1:  # the clocks change in between
            offsets = [
                datetime.datetime.fromtimestamp(time, zone).utcoffset()
                for time in self.time
            ]
        seconds = np.array([offset.total_seconds() for offset in offsets])
        # Parts of the day in local time, counted from the epoch
        parts = (np.array(self.time) + seconds) // (SECONDS_PER_HOUR * HOURS_PER_PART)
        firsts = [0, *(np.flatnonzero(parts[1:] != parts[:-1]) + 1).tolist()]
        num_parts = len(PARTS_OF_DAY)
        self._runs[time_zone] = [
            (row, int(part) % num_parts, int(part) // num_parts)
            for row, part in zip(firsts, parts[firsts].tolist())
        ]
        return self._runs[time_zone]

    def part(self, spans):
        """The PartOfDay of the hours in ``spans``, a tuple of (start, end)."""
        if spans in self._parts:
            return self._parts[spans]

        def pick(values):
            return [value for start, end in spans for value in values[start:end]]

        cloud = pick(self.cloud)
        known_cloud = [cover for cover in cloud if not math.isnan(cover)]
        cloud_cover_missing = len(known_cloud) * 2 < len(cloud)
        wind_texts = pick(self.wind_texts)
        self._parts[spans] = PartOfDay(
            num_hours=len(cloud),
            cloud_cover=0.0 if cloud_cover_missing else _median(known_cloud),
            cloud_cover_missing=cloud_cover_missing,
            visibility_texts=_lasting_visibility(
                pick(self.visibility_texts), any(pick(self.dense_fog))
            ),
            wind_text=_strongest_that_lasts(
                wind_texts, WIND_TEXTS, one_hour_is_enough="heavy-wind" in wind_texts
            ),
        )
        return self._parts[spans]

    def part_precipitation(self, spans, min_pop):
        """The PartPrecipitation of the hours in ``spans`` with at least ``min_pop``
        chance of precipitation."""
        if (spans, min_pop) in self._part_precipitation:
            return self._part_precipitation[spans, min_pop]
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

        accum_rows = [row for row in rows if self.has_accum[row]]
        storms = [text for text in pick(self.storms) if text]
        part = PartPrecipitation(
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
            storms=storms,
        )
        self._part_precipitation[spans, min_pop] = part
        return part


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
        first = bisect.bisect_right(runs, self.start, key=operator.itemgetter(0)) - 1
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

    def total_accumulation(self, kind):
        """
        Accumulation of "rain", "snow" (depth) or "ice" over every hour of the window,
        likely or not, for the expected-amount sentence. The summary text only describes
        the hours where precipitation is likely, but the forecast amount is the model's
        mean, which the unlikely hours still add to.
        """
        return _sequential_sum(getattr(self.columns, kind)[self.start : self.end])

    def accumulation_error(self, kind):
        """The error of total_accumulation, and whether any hour has error data."""
        error_mm, has_error = self.columns.accum_errors[kind]
        hours = slice(self.start, self.end)
        return _sequential_sum(error_mm[hours]), any(has_error[hours])


# %% A summary, step by step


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


class _Precipitation(NamedTuple):
    """What could be said of the precipitation of a window with its thunderstorms."""

    # What a sentence says of it, beside fog and wind
    condition: Condition
    # Name only its last period: "tapering off in the afternoon"
    is_tapering_off: bool
    # A thunderstorm to add after "with", and its periods when they are fewer
    storm_text: str | None
    storm_periods: list | None
    # The expected amount, a sentence of its own, or None
    amount: list | None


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

    # 2. What could be said
    fog_and_wind = _wind_and_fog(day)
    precipitation = _precipitation(day, fog_and_wind)
    if not fog_and_wind and not precipitation:
        return _describe_sky(day)
    conditions = list(fog_and_wind)
    if precipitation:
        conditions.insert(0, precipitation.condition)

    # 3. What is said: the most serious, joined when it happens at the same time
    sentences = choose_sentences(conditions, len(day.parts))
    sky, sky_periods = _overall_sky([part.cloud_cover for part in day.parts])
    is_first_wind = True
    texts = []
    for sentence in sentences:
        periods = sentence[0].periods
        said = [condition.text for condition in sentence]
        if precipitation and precipitation.condition in sentence:
            texts.append(
                _precipitation_sentence(day, precipitation, join_with_and(said))
            )
            if precipitation.amount:
                texts.append(precipitation.amount)
            continue
        # The first wind on its own takes the text of the main sky when it has the same
        # periods: "Partly cloudy and breezy throughout the day"
        if len(said) == 1 and said[0] in WIND_TEXTS and is_first_wind:
            is_first_wind = False
            if periods == sky_periods:
                said.insert(0, SKY_TEXTS[sky])
        texts.append(_sentence(day, join_with_and(said), periods))

    # 4. The icon of the most serious thing said. Possible precipitation has none in the
    # Dark Sky set. Before falling back to the sky, use the icon of fog, haze, smoke or
    # wind that isn't said: a hazy day with possible showers shouldn't get a partly-cloudy
    # icon.
    said = [
        condition
        for condition in conditions
        if any(condition in sentence for sentence in sentences)
    ]
    c_icon = most_serious_icon(said) or most_serious_icon(fog_and_wind)
    if c_icon is None:
        covers = [part.cloud_cover for part in day.parts]
        average = _sequential_sum(covers) / len(covers)
        c_icon = icon_of(SKY_TEXTS[sky_level(average)], icon_set, is_day_time)

    return c_icon, join_sentences(texts)


# %% What could be said: fog and wind, then precipitation


def _wind_and_fog(day):
    """What could be said of fog, smoke, mist or haze, and of the wind."""
    conditions = []

    # The strongest of the day is said of every part of the day that has any: readers
    # preferred "foggy" to "misty" for a part with an hour or two of fog. Fog and smoke
    # keep their own parts.
    found = [
        (idx, text)
        for idx, part in enumerate(day.parts)
        for text in part.visibility_texts
    ]
    for scale in visibility_scales([text for _, text in found]):
        in_scale = [(idx, text) for idx, text in found if text in scale]
        if not in_scale:
            continue
        text = max((text for _, text in in_scale), key=scale.index)
        conditions.append(
            Condition(
                [idx for idx, _ in in_scale],
                text,
                SERIOUSNESS[text],
                icon_of(text, day.icon_set),
            )
        )

    # So is the wind: "windy throughout the day" with a breezy evening
    wind = {idx: part.wind_text for idx, part in enumerate(day.parts) if part.wind_text}
    very_windy = [idx for idx, text in wind.items() if text == "heavy-wind"]
    is_windy_throughout = all(
        part.wind_text in ("medium-wind", "heavy-wind") for part in day.parts
    )
    if is_windy_throughout and len(very_windy) >= VERY_WINDY_DAY_MIN_PARTS:
        # Readers preferred this to "windy throughout the day, very windy until evening"
        very_windy = list(wind)

    # Otherwise only the parts with such an hour are very windy. The wind of the others is
    # said beside it, but only as background when it is a breeze or lasts all day: "windy
    # throughout the day" adds little to "very windy in the evening".
    other_wind = [text for idx, text in wind.items() if idx not in very_windy]
    if other_wind and len(wind) >= MILDER_CONDITION_MIN_SHARE * len(very_windy):
        text = max(other_wind, key=WIND_TEXTS.index)
        seriousness = SERIOUSNESS[text]
        if very_windy and (seriousness == MILD or is_windy_throughout):
            seriousness = BACKGROUND
        conditions.append(
            Condition(list(wind), text, seriousness, icon_of(text, day.icon_set))
        )
    if very_windy:
        conditions.append(
            Condition(
                very_windy, "heavy-wind", SEVERE, icon_of("heavy-wind", day.icon_set)
            )
        )
    return with_mild_visibility_behind(conditions)


def _precipitation(day, others):
    """
    The _Precipitation of the window, or None. ``others`` are the other Conditions that
    could be said.
    """
    if not any(day.hours.columns.falls[day.hours.start : day.hours.end]):
        return None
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
    storm_periods = [idx for idx in periods if falls[idx].storms]
    storms = {text for idx in storm_periods for text in falls[idx].storms}
    certain_storm = "thunderstorm" in storms
    storm_text = "thunderstorm" if certain_storm else "possible-thunderstorm"

    main_type = _what_falls(day, falls, periods, set().union(*mentioned))
    if main_type is None:
        return None
    main_text, second_text, amount = main_type

    text = ["and", main_text, second_text] if second_text else main_text
    hedged = main_text.startswith("possible-")
    storms_match = storm_periods == periods
    # Thunderstorms in exactly the precipitation periods replace the precipitation
    # text, unless they are only possible and the precipitation is likely:
    # "possible thunderstorms" alone would hedge the rain as well
    storms_replace = storms_match and (certain_storm or hedged)
    if storms_replace:
        text, hedged = storm_text, not certain_storm
        # Ordinary rain goes without saying, heavy rain, snow and ice don't
        beside = [
            precip_text
            for precip_text in (main_text, second_text)
            if precip_text and not is_covered_by_storm(precip_text)
        ]
        if certain_storm and beside:
            text = join_with_and([storm_text, *beside])

    # Keep a period with thunderstorms that accompany the precipitation, or they
    # would be described in a period the precipitation isn't ("rain from afternoon
    # until night, with thunderstorms in the morning"). Storms that replace the
    # precipitation text are trimmed along with it, but never a period with a severe
    # hour: heavy snow from 22:00 to 01:00 is "starting in the evening".
    severe_periods = [idx for idx in periods if _has_severe_hour(falls[idx])]
    periods, manner = _how_it_falls(
        day,
        falls,
        min_pop,
        periods,
        keep=severe_periods if storms_match else storm_periods + severe_periods,
        hedged=hedged,
        others=others,
    )
    if manner:
        text = [manner, text]

    # How much it matters against fog and wind, and its icon: as its most serious type, the
    # main one on a tie. A second type of rain or snow says nothing of its strength, and
    # one beside "possible" is only possible too. An amount worth giving makes it severe,
    # and so do certain thunderstorms, which take the icon even beside light rain.
    types = [main_text]
    if SERIOUSNESS[main_text] > MILD and second_text in ICY_TEXTS:
        types.append(second_text)
    most_serious = max(types, key=SERIOUSNESS.get)
    seriousness = SERIOUSNESS[most_serious]
    if seriousness > MILD and amount:
        seriousness = SEVERE
    icon = icon_of(most_serious, day.icon_set, day.is_day_time)
    if certain_storm:
        seriousness, icon = SEVERE, "thunderstorm"

    # Thunderstorms in only some of the precipitation periods are named with their own
    accompanied = bool(storm_periods) and not storms_match
    has_storm_beside = bool(storm_periods) and not storms_replace
    return _Precipitation(
        condition=Condition(periods, text, seriousness, icon),
        is_tapering_off=manner == "tapering-off",
        storm_text=storm_text if has_storm_beside else None,
        storm_periods=storm_periods if accompanied else None,
        amount=amount,
    )


def _enough_to_mention(amounts, limits):
    """The precipitation types with more than the least amount worth mentioning."""
    return {kind for kind, limit in limits.items() if amounts[kind] > limit}


def _what_falls(day, falls, periods, mentioned):
    """
    The precipitation of the whole window: its main type, a second one and the expected
    amount.

    Parameters:
    - falls (list): The PartPrecipitation of each part of the day.
    - periods (list): Indices of the parts with enough of it.
    - mentioned (set): The types some part has enough of: a trace of snow must not
      make "Rain" into "Rain and snow".

    Returns:
    - tuple | None: The text of the main type, the text of the second one or None, and
      the amount or None. None when every hour with precipitation has a chance of 0.
    """
    rain, snow, sleet, freezing_rain = (
        sum(part.amounts[kind] for part in falls) if kind in mentioned else 0.0
        for kind in ("rain", "snow", "sleet", "freezing_rain")
    )
    ice = sleet + freezing_rain
    max_pop = max(falls[idx].max_pop for idx in periods)
    if not max_pop > 0:
        return None

    main_type, second = dominant_precip_type(
        rain,
        snow,
        sleet,
        freezing_rain,
        most_common([hour_type for idx in periods for hour_type in falls[idx].types]),
    )
    rain_rate, snow_rate, ice_rate = (
        max(rates) for rates in zip(*(part.rates for part in falls))
    )
    text = calculate_precip_text(
        main_type,
        "hourly",
        rain,
        snow,
        ice,
        max_pop,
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
        totals = {
            kind: day.hours.total_accumulation(kind) if likely_total > 0 else 0.0
            for kind, likely_total in (("rain", rain), ("snow", snow), ("ice", ice))
        }
        # Named as the summary names it, though the amount counts every kind of ice
        ice_text = "medium-sleet" if sleet > freezing_rain else "medium-freezing-rain"
        amount = _expected_accumulation_sentence(
            day.hours, totals, ice_text, day.unit_system
        )

    return text, second, amount


def _has_severe_hour(part):
    """Whether an hour of a PartPrecipitation has something that CONDITIONS calls severe:
    a certain thunderstorm, plain or heavy rain or snow, or any sleet or freezing rain."""
    rain_rate, snow_rate, ice_rate = part.rates
    return (
        "thunderstorm" in part.storms
        or rain_rate >= PRECIP_INTENSITY_THRESHOLDS["mid"]
        or snow_rate >= SNOW_INTENSITY_THRESHOLDS["mid"]
        or ice_rate > 0
    )


def _how_it_falls(day, falls, min_pop, periods, *, keep, hedged, others):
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
    - others (list): The other things that could be said.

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
        or any(periods == other.periods for other in others)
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


def _wet_spells(hourly_wet):
    """Runs of consecutive wet hours, as lists of hour indices."""
    spells = []
    for idx, is_wet in enumerate(hourly_wet):
        if not is_wet:
            continue
        if spells and spells[-1][-1] == idx - 1:
            spells[-1].append(idx)
        else:
            spells.append([idx])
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


def _expected_accumulation_sentence(hours, totals, ice_text, unit_system):
    """
    Builds the "N of <type> expected" sentence for a significant amount of
    precipitation, e.g. ["of-expected", ["millimeters", ["range", 7, 16]], "medium-rain"].

    Parameters:
    - hours (HourWindow): The hours it is about.
    - totals (dict): Accumulation (mm) for "rain", "snow" (depth) and "ice".
    - ice_text (str): "medium-sleet" or "medium-freezing-rain".
    - unit_system (str): Unit system for display ("us", "si", "ca", "uk").

    Returns:
    - list | None: The sentence, or None if no type reaches its threshold.
    """
    liquid = {**totals, "snow": totals["snow"] / SNOW_TO_LIQUID_RATIO}
    accum_type = max(liquid, key=liquid.get)
    for hazardous_type, min_mm in EXPECTED_ACCUM_TYPE_MIN_MM.items():
        if totals[hazardous_type] > min_mm:
            accum_type = hazardous_type
            break
    if totals[accum_type] < EXPECTED_ACCUM_SENTENCE_MIN_MM[accum_type]:
        return None

    metric_unit = "centimeters" if accum_type == "snow" else "millimeters"
    amount = _accumulation_amount(
        totals[accum_type],
        *hours.accumulation_error(accum_type),
        "inches" if unit_system == "us" else metric_unit,
    )
    type_text = ice_text if accum_type == "ice" else f"medium-{accum_type}"
    return ["of-expected", amount, type_text]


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
    - list: The accumulation text.
    """
    mm_per_unit = {
        "inches": MM_PER_INCH,
        "centimeters": MM_PER_CENTIMETER,
        "millimeters": 1,
    }[unit_str]
    accum_display = total_accum / mm_per_unit
    spread_display = total_error / mm_per_unit / 2
    less_than_tolerance = LESS_THAN_TOLERANCE / mm_per_unit

    # Without error data (ERA5, etc.) or with a zero spread there is no range
    if (
        not has_error_data
        or math.isnan(spread_display)
        or spread_display <= EXPECTED_ACCUM_MIN_SPREAD
    ):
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


# %% When it happens


def _precipitation_sentence(day, precipitation, text):
    """
    Says when precipitation falls, with its thunderstorms.

    Thunderstorms in only some of its periods are attached to it: "Rain, with possible
    thunderstorms starting in the afternoon." Listing both separately ("Rain throughout
    the day and thunderstorms in the afternoon") reads awkwardly and can get very long.
    Alongside them, all-day precipitation is the bare condition ("Rain, with ..."), as in
    half-day summaries. In the same periods the time phrase isn't repeated: "Light rain
    in the afternoon, with possible thunderstorms."

    Parameters:
    - precipitation (_Precipitation): What falls.
    - text (str | list): Its text, joined with that of fog and wind in the same periods.
    """
    some_periods = precipitation.storm_periods
    sentence = _sentence(
        day,
        text,
        precipitation.condition.periods,
        ending=precipitation.is_tapering_off,
        bare=some_periods is not None,
        for_night=some_periods is None,
    )
    if precipitation.storm_text is None:
        return sentence
    storm = precipitation.storm_text
    if some_periods is not None:
        storm = _sentence(day, storm, some_periods)
    return ["accompanied-by", sentence, storm]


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
        return ["during", join_with_and(single_periods)]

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
    return join_with_and(run_phrases)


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


# %% The sky, when there is nothing else to say


def _describe_sky(day):
    """
    The (icon, text) of a window with nothing else to say: a change over the window
    ("clearing", "X becoming Y"), otherwise periods split between two neighbouring
    levels ("generally overcast", "partly cloudy to mostly cloudy"), otherwise the
    overall level (see _overall_sky).
    """
    level, periods = _overall_sky([part.cloud_cover for part in day.parts])
    text = SKY_TEXTS[level]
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
    icon = icon_of(SKY_TEXTS[level], day.icon_set, day.is_day_time)
    return icon, join_sentences([_sentence(day, text, periods)])


def _overall_sky(cloud_covers):
    """
    The sky cover that stands for the whole window, from the cloud cover of each
    period: the most common level (the first one on a tie), or the cloudiest
    period when they all differ.

    Returns:
    - tuple: (index in SKY_TEXTS, indices of the periods with it)
    """
    levels = [sky_level(cover) for cover in cloud_covers]
    if len(levels) > 1 and len(set(levels)) == len(levels):
        cloudiest = max(range(len(levels)), key=cloud_covers.__getitem__)
        return levels[cloudiest], [cloudiest]
    common = most_common(levels)
    return common, [idx for idx, level in enumerate(levels) if level == common]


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

    smoothed = [_smoothed_cloud_cover(cloud_covers, idx) for idx in range(num_hours)]
    levels = [sky_level(cover) for cover in smoothed]
    direction = 1 if end_level > start_level else -1

    # First hour from which the cloud stays near the new level
    settle_hour = len(levels) - 1
    while settle_hour > 0 and abs(levels[settle_hour - 1] - end_level) <= 1:
        settle_hour -= 1
    while levels[settle_hour] != end_level:
        settle_hour += 1

    # Last hour still at the starting level before the change
    leave_hour = max(idx for idx in range(settle_hour) if levels[idx] == start_level)

    if any(abs(level - start_level) > 1 for level in levels[:leave_hour]) or any(
        direction * (smoothed[idx + 1] - smoothed[idx])
        < -CLOUD_TREND_REVERSAL_TOLERANCE
        for idx in range(leave_hour, settle_hour)
    ):
        return None

    if settle_hour - leave_hour >= CLOUD_TREND_MIN_HOURS:
        trend_text = "increasing" if direction > 0 else "clearing"
        trend_periods = sorted(set(hour_period_idx[leave_hour + 1 : settle_hour + 1]))
        return trend_text, trend_periods

    becoming_text = [
        "becoming",
        SKY_TEXTS[start_level],
        SKY_TEXTS[end_level],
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
            return ["generally", SKY_TEXTS[level]], all_periods
    return ["to", SKY_TEXTS[low_level], SKY_TEXTS[high_level]], all_periods


def _smoothed_cloud_cover(cloud_covers, hour_idx):
    """
    Centred rolling median of the hourly cloud cover at one hour
    (CLOUD_SMOOTHING_HOURS wide, narrower at the ends of the window). Removes
    the short spikes some models produce without blurring the edge of a real
    change. The cloud cover must not be missing (NaN).
    """
    half_width = CLOUD_SMOOTHING_HOURS // 2
    return _median(
        cloud_covers[max(0, hour_idx - half_width) : hour_idx + half_width + 1]
    )
