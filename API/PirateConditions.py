# %% The weather a summary can name, and how it chooses what to say. Used by every
# summary: now, each hour, day and night, day, next 24 hours and week.
#
# The hour, the day and the week used to decide this separately and disagreed: fog hidden
# by one breezy hour, very strong wind left out beside drizzle, an icon of something the
# text didn't mention. In the order the work happens:
#   1. CONDITIONS         every text with how serious it is and its icons
#   2. visibility_text    what one hour has: fog, smoke, mist or haze, and
#      wind_text          breezy, windy or very windy
#   3. choose_sentences   joins what happens at the same time and keeps what matters most
#
# Limits, with their units, are in API/constants/text_const.py.
import math
from bisect import bisect_left
from typing import NamedTuple

from API.constants.api_const import PRECIP_TYPES
from API.constants.text_const import (
    CLOUD_COVER_THRESHOLDS,
    DENSE_FOG_THRESHOLD_METERS,
    FOG_MAX_LIQUID_INTENSITY,
    FOG_MAX_SNOW_INTENSITY,
    FOG_THRESHOLD_METERS,
    MIST_THRESHOLD_METERS,
    PRECIP_PROB_THRESHOLD,
    SMOKE_CONCENTRATION_THRESHOLD_UGM3,
    TEMP_DEWPOINT_SPREAD_FOR_FOG,
    TEMP_DEWPOINT_SPREAD_FOR_MIST,
    WIND_GUST_HEAVY_THRESHOLD,
    WIND_THRESHOLDS,
)

# %% 1. The texts

# How much a condition matters to a reader. A summary keeps the two most serious things
# and everything SEVERE. The levels are compared, never added up, so that several mild
# conditions can't push out a severe one.
SEVERE = 4  # Danger or real disruption
NOTABLE = 3  # Light rain or snow
MODERATE = 2  # Windy, smoke
MILD = 1  # Breezy, mist, haze, and anything only "possible"
BACKGROUND = 0  # The sky: when there is nothing else

# Each text: how serious it is, its Dark Sky icon and its Pirate icon. "day-or-night"
# becomes "day" or "night" (see icon_of).
CONDITIONS = {
    "haze": (MILD, "fog", "haze"),
    "mist": (MILD, "fog", "mist"),
    "smoke": (MODERATE, "fog", "smoke"),
    "fog": (SEVERE, "fog", "fog"),
    "light-wind": (MILD, "wind", "breezy"),
    "medium-wind": (MODERATE, "wind", "wind"),
    "heavy-wind": (SEVERE, "wind", "dangerous-wind"),
    "possible-thunderstorm": (MILD, None, "possible-thunderstorm-day-or-night"),
    "thunderstorm": (SEVERE, "thunderstorm", "thunderstorm"),
    "very-light-rain": (NOTABLE, "rain", "drizzle"),
    "light-rain": (NOTABLE, "rain", "light-rain"),
    "medium-rain": (SEVERE, "rain", "rain"),
    "heavy-rain": (SEVERE, "rain", "heavy-rain"),
    "very-light-snow": (NOTABLE, "snow", "flurries"),
    "light-snow": (NOTABLE, "snow", "light-snow"),
    "medium-snow": (SEVERE, "snow", "snow"),
    "heavy-snow": (SEVERE, "snow", "heavy-snow"),
    "very-light-sleet": (SEVERE, "sleet", "very-light-sleet"),
    "light-sleet": (SEVERE, "sleet", "light-sleet"),
    "medium-sleet": (SEVERE, "sleet", "sleet"),
    "heavy-sleet": (SEVERE, "sleet", "heavy-sleet"),
    "very-light-freezing-rain": (SEVERE, "sleet", "freezing-drizzle"),
    "light-freezing-rain": (SEVERE, "sleet", "light-freezing-rain"),
    "medium-freezing-rain": (SEVERE, "sleet", "sleet"),
    "heavy-freezing-rain": (SEVERE, "sleet", "heavy-freezing-rain"),
    "very-light-precipitation": (NOTABLE, "rain", "precipitation"),
    "light-precipitation": (NOTABLE, "rain", "precipitation"),
    "medium-precipitation": (SEVERE, "rain", "precipitation"),
    "heavy-precipitation": (SEVERE, "rain", "precipitation"),
    "mixed-precipitation": (SEVERE, "sleet", "mixed"),
    # Precipitation that is only possible has no Dark Sky icon. The Pirate set has one for
    # each kind, but none for mixed precipitation.
    "possible-very-light-rain": (MILD, None, "possible-rain-day-or-night"),
    "possible-light-rain": (MILD, None, "possible-rain-day-or-night"),
    "possible-medium-rain": (MILD, None, "possible-rain-day-or-night"),
    "possible-heavy-rain": (MILD, None, "possible-rain-day-or-night"),
    "possible-very-light-snow": (MILD, None, "possible-snow-day-or-night"),
    "possible-light-snow": (MILD, None, "possible-snow-day-or-night"),
    "possible-medium-snow": (MILD, None, "possible-snow-day-or-night"),
    "possible-heavy-snow": (MILD, None, "possible-snow-day-or-night"),
    "possible-very-light-sleet": (MILD, None, "possible-sleet-day-or-night"),
    "possible-light-sleet": (MILD, None, "possible-sleet-day-or-night"),
    "possible-medium-sleet": (MILD, None, "possible-sleet-day-or-night"),
    "possible-heavy-sleet": (MILD, None, "possible-sleet-day-or-night"),
    "possible-very-light-freezing-rain": (
        MILD,
        None,
        "possible-freezing-rain-day-or-night",
    ),
    "possible-light-freezing-rain": (MILD, None, "possible-freezing-rain-day-or-night"),
    "possible-medium-freezing-rain": (
        MILD,
        None,
        "possible-freezing-rain-day-or-night",
    ),
    "possible-heavy-freezing-rain": (MILD, None, "possible-freezing-rain-day-or-night"),
    "possible-very-light-precipitation": (
        MILD,
        None,
        "possible-precipitation-day-or-night",
    ),
    "possible-light-precipitation": (MILD, None, "possible-precipitation-day-or-night"),
    "possible-medium-precipitation": (
        MILD,
        None,
        "possible-precipitation-day-or-night",
    ),
    "possible-heavy-precipitation": (MILD, None, "possible-precipitation-day-or-night"),
    "possible-mixed-precipitation": (MILD, None, "possible-sleet-day-or-night"),
    "clear": (BACKGROUND, "clear-day-or-night", "clear-day-or-night"),
    "very-light-clouds": (
        BACKGROUND,
        "clear-day-or-night",
        "mostly-clear-day-or-night",
    ),
    "light-clouds": (
        BACKGROUND,
        "partly-cloudy-day-or-night",
        "partly-cloudy-day-or-night",
    ),
    "medium-clouds": (
        BACKGROUND,
        "partly-cloudy-day-or-night",
        "mostly-cloudy-day-or-night",
    ),
    "heavy-clouds": (BACKGROUND, "cloudy", "cloudy"),
}

# From mild to severe
VISIBILITY_TEXTS = ("haze", "mist", "smoke", "fog")
# The same apart: damp air and dry air (see visibility_scales)
FOG_TEXTS = ("mist", "fog")
SMOKE_TEXTS = ("haze", "smoke")
WIND_TEXTS = ("light-wind", "medium-wind", "heavy-wind")
SKY_TEXTS = (
    "clear",
    "very-light-clouds",
    "light-clouds",
    "medium-clouds",
    "heavy-clouds",
)
SKY_LIMITS = tuple(
    CLOUD_COVER_THRESHOLDS[level]
    for level in ("mostly_clear", "partly_cloudy", "mostly_cloudy", "cloudy")
)

# The texts of each precipitation type from very light to heavy. "none" is precipitation
# of an unknown type, and mixed precipitation has no strength.
PRECIP_TEXTS = {
    PRECIP_TYPES["rain"]: (
        "very-light-rain",
        "light-rain",
        "medium-rain",
        "heavy-rain",
    ),
    PRECIP_TYPES["snow"]: (
        "very-light-snow",
        "light-snow",
        "medium-snow",
        "heavy-snow",
    ),
    PRECIP_TYPES["sleet"]: (
        "very-light-sleet",
        "light-sleet",
        "medium-sleet",
        "heavy-sleet",
    ),
    PRECIP_TYPES["ice"]: (
        "very-light-freezing-rain",
        "light-freezing-rain",
        "medium-freezing-rain",
        "heavy-freezing-rain",
    ),
    PRECIP_TYPES["none"]: (
        "very-light-precipitation",
        "light-precipitation",
        "medium-precipitation",
        "heavy-precipitation",
    ),
    PRECIP_TYPES["mixed"]: ("mixed-precipitation",) * 4,
}

# Sleet and freezing rain as the second type of a day
ICY_TEXTS = ("medium-sleet", "medium-freezing-rain")

SERIOUSNESS = {text: row[0] for text, row in CONDITIONS.items()}


def is_covered_by_storm(precip_text):
    """Whether precipitation goes without saying beside a certain thunderstorm: ordinary
    rain and what is only possible do, heavy rain, snow and ice don't."""
    return precip_text.startswith("possible-") or precip_text in (
        "very-light-rain",
        "light-rain",
        "medium-rain",
        "very-light-precipitation",
        "light-precipitation",
        "medium-precipitation",
    )


def icon_of(text, icon_set, is_day=True):
    """The icon of a text in the "darksky" or "pirate" set, or None."""
    _, darksky_icon, pirate_icon = CONDITIONS[text]
    icon = pirate_icon if icon_set == "pirate" else darksky_icon
    if icon is None:
        return None
    return icon.replace("day-or-night", "day" if is_day else "night")


def sky_level(cloud_cover):
    """The index in SKY_TEXTS of a cloud cover (0.0 to 1.0), clear when missing."""
    return bisect_left(SKY_LIMITS, cloud_cover)


# %% 2. What one hour has


def visibility_text(visibility, temperature, dew_point, wind_speed, smoke):
    """
    Fog, smoke, mist or haze in one hour, or None. A missing value (NaN) passes no test.

    Parameters:
    - visibility (float): In metres
    - temperature, dew_point (float): In °C
    - wind_speed (float): In m/s
    - smoke (float): PM2.5 in µg/m³
    """
    if not visibility < MIST_THRESHOLD_METERS:
        return None
    spread = temperature - dew_point
    if math.isnan(spread):
        return None
    # Strong wind mixes out fog and mist
    is_calm = not wind_speed >= WIND_THRESHOLDS["light"]
    if (
        visibility < FOG_THRESHOLD_METERS
        and spread <= TEMP_DEWPOINT_SPREAD_FOR_FOG
        and is_calm
    ):
        return "fog"
    if smoke >= SMOKE_CONCENTRATION_THRESHOLD_UGM3:
        return "smoke"
    if spread > TEMP_DEWPOINT_SPREAD_FOR_MIST:
        return "haze"
    return "mist" if is_calm else None


def visibility_scales(texts):
    """
    Which of the visibility texts found in some hours, parts of the day or days can stand
    for each other, each scale from mild to severe: the strongest of a scale names them.

    "Foggy" can stand for mist but not for smoke or haze, and "smoky" for haze but not for
    fog. Mist and haze alone stay together: a small change of the dew point turns one into
    the other.
    """
    if any(text and SERIOUSNESS[text] > MILD for text in texts):
        return FOG_TEXTS, SMOKE_TEXTS
    return (VISIBILITY_TEXTS,)


def is_dense_fog(text, visibility):
    """Whether an hour's fog is dense enough (m) to be said of a day from one hour."""
    return text == "fog" and visibility < DENSE_FOG_THRESHOLD_METERS


def is_too_wet_for_fog(rain_rate, snow_rate, ice_rate, chance):
    """
    Whether likely precipitation (mm/h) lowers the visibility of an hour by itself, so
    that it isn't fog. Unlikely precipitation doesn't: its intensity is a small ensemble
    tail, and counting it hid all-day haze behind possible showers.
    """
    return chance >= PRECIP_PROB_THRESHOLD and (
        rain_rate > FOG_MAX_LIQUID_INTENSITY
        or snow_rate > FOG_MAX_SNOW_INTENSITY
        or ice_rate > FOG_MAX_LIQUID_INTENSITY
    )


def wind_text(wind_speed, wind_gust):
    """Breezy, windy or very windy in one hour (m/s), or None."""
    if wind_speed >= WIND_THRESHOLDS["heavy"] or wind_gust >= WIND_GUST_HEAVY_THRESHOLD:
        return "heavy-wind"
    if wind_speed >= WIND_THRESHOLDS["mid"]:
        return "medium-wind"
    if wind_speed >= WIND_THRESHOLDS["light"]:
        return "light-wind"
    return None


# %% 3. What a summary says of it


class Condition(NamedTuple):
    """One thing a summary could say. A day and a week choose between the same kind of
    record, so that neither can hide a severe one."""

    # Where it happens: indices of the parts of a day or of the days of a week
    periods: list
    text: str | list
    seriousness: int
    icon: str | None


def with_mild_visibility_behind(conditions):
    """The Conditions with mist and haze as background when fog or smoke is among them:
    the haze of a foggy day mustn't take the room of its rain or wind."""
    if not any(condition.text in ("smoke", "fog") for condition in conditions):
        return conditions
    return [
        condition._replace(seriousness=BACKGROUND)
        if condition.text in ("haze", "mist")
        else condition
        for condition in conditions
    ]


def is_severe(sentence):
    """Whether a sentence (a list of Conditions) says something severe."""
    return any(condition.seriousness == SEVERE for condition in sentence)


def _most_serious(sentences, room):
    """The ``room`` most serious sentences, the earlier one on a tie, and every severe
    one, in their own order."""
    ranked = sorted(
        sentences,
        key=lambda sentence: -max(condition.seriousness for condition in sentence),
    )
    num_severe = sum(is_severe(sentence) for sentence in sentences)
    kept = ranked[: max(room, num_severe)]
    return [sentence for sentence in sentences if sentence in kept]


def choose_sentences(conditions, num_periods, room=2):
    """
    Joins the conditions of the same periods into sentences and keeps the most serious.

    A background condition is only said when there is nothing else. A third sentence is
    for what lasts half the window beside something severe that is shorter: an hour of
    dense fog mustn't hide a windy day.

    Parameters:
    - conditions (list): The Conditions, in the order a sentence names them.
    - num_periods (int): The number of periods of the window.
    - room (int): How many sentences there are, apart from severe and lasting ones.

    Returns:
    - list: The sentences, each a list of Conditions: those of the whole window first,
      then by start.
    """
    worth_saying = [
        condition for condition in conditions if condition.seriousness > BACKGROUND
    ]
    if len(worth_saying) > 1:
        conditions = worth_saying

    by_periods = {}
    for condition in conditions:
        by_periods.setdefault(tuple(condition.periods), []).append(condition)
    sentences = [
        by_periods[periods]
        for periods in sorted(
            by_periods, key=lambda periods: (len(periods) < num_periods, periods[0])
        )
    ]
    if len(sentences) <= room:
        return sentences

    kept = _most_serious(sentences, room)
    shortest_severe = min(
        (len(sentence[0].periods) for sentence in kept if is_severe(sentence)),
        default=num_periods,
    )
    lasting = [
        sentence
        for sentence in sentences
        if sentence not in kept
        and len(sentence[0].periods) * 2 >= num_periods
        and len(sentence[0].periods) > shortest_severe
    ]
    kept += _most_serious(lasting, room=1)
    return [sentence for sentence in sentences if sentence in kept]


def join_with_and(texts):
    """[a, b, c] -> ["and", a, ["and", b, c]]."""
    joined = texts[-1]
    for text in reversed(texts[:-1]):
        joined = ["and", text, joined]
    return joined


def join_sentences(texts):
    """One summary of several sentences."""
    joined = ["sentence", texts[-1]]
    for text in reversed(texts[:-1]):
        joined = ["multiple-sentences", ["sentence", text], joined]
    return joined


def most_serious_icon(conditions):
    """The icon of the most serious condition that has one, or None. The first one wins a
    tie: precipitation, then fog, then wind."""
    with_icon = [condition for condition in conditions if condition.icon]
    if not with_icon:
        return None
    return max(with_icon, key=lambda condition: condition.seriousness).icon


def leaves(text):
    """The translation keys in a summary, in order."""
    if isinstance(text, str):
        yield text
    elif isinstance(text, list):
        for part in text:
            yield from leaves(part)
