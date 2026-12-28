"""What no summary may get wrong, whatever the weather: words that can't be translated,
icons nobody draws, and severe weather that is left out."""

import random

import pytest

from API.PirateConditions import (
    CONDITIONS,
    ICY_TEXTS,
    PRECIP_TEXTS,
    SERIOUSNESS,
    SEVERE,
    icon_of,
    leaves,
)
from API.PirateDailyText import calculate_day_text
from API.PirateText import calculate_text
from API.PirateWeeklyText import calculate_weekly_text
from tests.helpers.text import BASE_TIME, HOUR, make_hours

# The icons apps know (docs/SUMMARY.md, and the Pirate set's additions)
DARK_SKY_ICONS = {
    *("clear-day", "clear-night", "cloudy", "partly-cloudy-day"),
    *("partly-cloudy-night", "rain", "snow", "sleet", "wind", "fog", "thunderstorm"),
}
PIRATE_ICONS = DARK_SKY_ICONS | {
    *("mostly-clear-day", "mostly-clear-night"),
    *("mostly-cloudy-day", "mostly-cloudy-night"),
    *("drizzle", "light-rain", "heavy-rain", "flurries", "light-snow", "heavy-snow"),
    *("very-light-sleet", "light-sleet", "heavy-sleet", "freezing-drizzle"),
    *("light-freezing-rain", "heavy-freezing-rain", "precipitation", "mixed"),
    *("haze", "mist", "smoke", "breezy", "dangerous-wind"),
    *(
        f"possible-{kind}-{time}"
        for kind in (
            *("thunderstorm", "rain", "snow", "sleet", "freezing-rain"),
            "precipitation",
        )
        for time in ("day", "night")
    ),
}


def test_every_text_has_translations_and_icons():
    """One text without a translation fails the whole summary of a language, and an icon
    nobody draws leaves an app without one, as "dangerous-windy" did."""
    loader = pytest.importorskip("pirateweather_translations.dynamic_loader")
    texts = list(CONDITIONS)
    # Fog and very strong wind of a week can share a sentence
    texts.append(
        ["and", ["during", "fog", "monday"], ["during", "heavy-wind", "friday"]]
    )

    for language, translation in loader.load_all_translations().items():
        for text in texts:
            assert translation.translate(["sentence", text]), language
    for text in CONDITIONS:
        for is_day in (True, False):
            assert icon_of(text, "darksky", is_day) in DARK_SKY_ICONS | {None}
            assert icon_of(text, "pirate", is_day) in PIRATE_ICONS | {None}


LIKELY_RAIN = {"precipType": "rain", "precipProbability": 0.95}
# Severe weather of an hour, and the texts of which a summary has to say one
SEVERE_HOURS = (
    ({"windSpeed": 22.0}, {"heavy-wind"}),
    ({"windSpeed": 12.0, "windGust": 31.0}, {"heavy-wind"}),
    (
        {
            "windSpeed": 1.0,
            "visibility": 200,
            "dewPoint": 24.5,
            "smoke": 0.0,
            "precipProbability": 0.0,
            "rainIntensity": 0.0,
            "liquidAccumulation": 0.0,
            "snowIntensity": 0.0,
            "snowAccumulation": 0.0,
        },
        {"fog"},
    ),
    (
        {
            **LIKELY_RAIN,
            "rainIntensity": 6.0,
            "liquidAccumulation": 6.0,
            "cape": 5000,
        },
        {"thunderstorm"},
    ),
    (
        {**LIKELY_RAIN, "rainIntensity": 30.0, "liquidAccumulation": 30.0},
        {"heavy-rain", "thunderstorm"},
    ),
    (
        {
            "precipType": "snow",
            "precipProbability": 0.95,
            "rainIntensity": 0.0,
            "liquidAccumulation": 0.0,
            "snowIntensity": 50.0,
            "snowAccumulation": 50.0,
        },
        {"heavy-snow"},
    ),
    (
        {
            "precipType": "ice",
            "precipProbability": 0.95,
            "rainIntensity": 0.0,
            "liquidAccumulation": 0.0,
            "iceIntensity": 0.5,
            "iceAccumulation": 0.5,
        },
        # Beside rain it is the second type, which has no strength
        {
            "very-light-freezing-rain",
            "light-freezing-rain",
            "medium-freezing-rain",
            "mixed-precipitation",
        },
    ),
)
PARTS_OF_DAY = ("morning", "afternoon", "evening", "night")
# What the rest of the day can be like
OTHER_WEATHER = (
    {},
    {"windSpeed": 8.0},
    {"windSpeed": 12.0},
    {"windSpeed": 1.0, "visibility": 3000, "dewPoint": 23.0},
    {"visibility": 3000, "dewPoint": 10.0},
    {"visibility": 3000, "dewPoint": 10.0, "smoke": 60.0},
    {**LIKELY_RAIN, "rainIntensity": 0.5, "liquidAccumulation": 0.5},
    {
        "precipType": "snow",
        "precipProbability": 0.15,
        "snowIntensity": 2.0,
        "snowAccumulation": 2.0,
    },
    {
        "precipType": "rain",
        "precipProbability": 0.15,
        "rainIntensity": 0.5,
        "liquidAccumulation": 0.5,
    },
)


def _day_with_a_severe_hour(seed):
    """24 hours from 06:00 with other weather in every part of the day, and one to three
    severe hours, which can be in two parts."""
    generator = random.Random(seed)
    hours = make_hours(24, BASE_TIME + 6 * HOUR, temperature=25.0)
    for part in range(4):
        weather = generator.choice(OTHER_WEATHER)
        for hour in hours[part * 6 : part * 6 + 6]:
            hour.update(weather)
    severe, expected = generator.choice(SEVERE_HOURS)
    start = generator.randrange(22)
    severe_hours = range(start, start + generator.choice((1, 2, 3)))
    for index in severe_hours:
        hours[index].update(severe)
    return hours, severe_hours, expected


def _parts_named(text, wanted):
    """The indices of the parts of the day of which a summary says a ``wanted`` text."""
    if isinstance(text, str):
        return set(range(4)) if text in wanted else set()
    kind, said, *names = text
    if kind == "accompanied-by":
        # "Rain in the evening, with thunderstorms": a bare storm has the parts of the rain
        if isinstance(names[0], str) and names[0] in wanted:
            return _parts_named(said, set(leaves(said)))
        return _parts_named(said, wanted) | _parts_named(names[0], wanted)
    if kind in ("sentence", "multiple-sentences", "and"):
        return set().union(*(_parts_named(part, wanted) for part in text[1:]))
    if kind == "of-expected" or not wanted & set(leaves(said)):
        return set()
    parts = [PARTS_OF_DAY.index(name) for name in leaves(names) if name in PARTS_OF_DAY]
    if kind == "until" or "tapering-off" in said:
        return set(range(parts[0] + (kind == "during")))
    if kind == "starting":
        return set(range(parts[0], 4))
    if kind == "starting-continuing-until":
        return set(range(parts[0], parts[1]))
    if kind == "until-starting-again":
        return set(range(parts[0])) | set(range(parts[1], 4))
    # "during" its parts, or the whole day
    return set(parts) or set(range(4))


def _parts_with(hours, is_damp):
    """The parts of the day with low visibility in damp air (fog, mist) or in dry air."""
    return {
        index // 6
        for index, hour in enumerate(hours)
        if hour["visibility"] < 5000
        and (hour["temperature"] - hour["dewPoint"] <= 3) == is_damp
    }


def _conditions_said(text):
    """The conditions a summary says. Without the type of an expected amount and without
    a day's second type of plain rain or snow, which don't say how strong it is, and
    without the second type of a day whose "possible" covers both."""
    if isinstance(text, str):
        return [text] if text in CONDITIONS else []
    if not isinstance(text, list) or text[0] == "of-expected":
        return []
    if text[0] == "and" and isinstance(text[1], str) and "-" in text[1]:
        main, second = text[1], text[2]
        is_hedged = main.startswith("possible-") and second in ICY_TEXTS
        if is_hedged or second in ("medium-rain", "medium-snow"):
            return _conditions_said(main)
    return [said for part in text[1:] for said in _conditions_said(part)]


def _icon_fits(text, icon, icon_set, is_day=True, only_severe=False):
    """Whether no condition a summary says is more serious than the one its icon shows.
    Conditions without an icon, as "possible" ones in the Dark Sky set, don't count."""
    said = [said for said in _conditions_said(text) if icon_of(said, icon_set)]
    most_serious = max((SERIOUSNESS[text] for text in said), default=0)
    if only_severe and most_serious < SEVERE:
        return True
    shown = [
        SERIOUSNESS[text] for text in said if icon_of(text, icon_set, is_day) == icon
    ]
    return max(shown, default=0) >= most_serious


def _week_with(day_text, hours, index):
    """A dry week but for one day with these hours. Its chance and amounts are those of
    the calendar day, which can be likelier than the hours from 06:00 its text is about."""
    week = [
        {
            "time": BASE_TIME + day * 24 * HOUR,
            "icon": "clear-day",
            "precipType": "none",
            "precipProbability": 0.0,
            "liquidAccumulation": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "temperatureHigh": 20.0,
            "summaryText": ["for-day", "clear"],
        }
        for day in range(8)
    ]
    for key in ("liquidAccumulation", "snowAccumulation", "iceAccumulation"):
        week[index][key] = sum(hour[key] for hour in hours)
    week[index].update(precipType="rain", precipProbability=0.33, summaryText=day_text)
    return week


def test_severe_weather_is_always_said():
    """The promise of the summaries: very strong wind, dense fog, a certain thunderstorm,
    freezing rain and heavy rain or snow are said from a single hour on and of the right
    part of the day, whatever else happens. "Drizzle and windy" for a day with a
    hurricane's gusts, a storm named in the wrong half of the day, or a week that only
    says "Light rain" of a day of rain and freezing rain, is the failure to prevent.

    Nor is anything made worse than it is: smoke isn't called fog, and precipitation that
    is only possible isn't certain in the week. The icon shows the most serious thing the
    text says, and not the rain of "Rain and freezing rain"."""
    certain_precipitation = {text for texts in PRECIP_TEXTS.values() for text in texts}
    for seed in range(800):
        hours, severe_hours, expected = _day_with_a_severe_hour(seed)
        severe_parts = {index // 6 for index in severe_hours}

        _, day_text = calculate_day_text(hours, True, "UTC", "day")
        _, next_24_hours = calculate_day_text(hours, True, "UTC", "hour")

        assert severe_parts <= _parts_named(day_text, expected), seed
        assert _parts_named(day_text, {"fog"}) <= _parts_with(hours, True), seed
        assert _parts_named(day_text, {"smoke"}) <= _parts_with(hours, False), seed
        for half, start in ((0, 0), (1, 12)):
            _, half_text = calculate_day_text(
                hours[start : start + 12], half == 0, "UTC", "daily", half_day=True
            )
            parts_of_half = {half * 2, half * 2 + 1}
            named = _parts_named(half_text, expected)
            assert severe_parts & parts_of_half <= named, seed
        assert expected & set(leaves(next_24_hours)), seed
        hour_text, _ = calculate_text(hours[severe_hours[0]], True, "hour")
        assert expected & set(leaves(hour_text)), seed
        # Lightning makes a thunderstorm of any precipitation and hides nothing severe
        severe_hour = hours[severe_hours[0]]
        text, _ = calculate_text(severe_hour, True, "current", lightning_nearby=True)
        assert (expected - {"thunderstorm"} or expected) & set(leaves(text)), seed

        # A week of rain with few storms calls them possible
        if "thunderstorm" in expected:
            expected = expected | {"possible-thunderstorm"}
        week = _week_with(day_text, hours, seed % 8)
        week_text, _ = calculate_weekly_text(week, "UTC")
        assert expected & set(leaves(week_text)), seed
        if all(hour["precipProbability"] < 0.25 for hour in hours):
            assert certain_precipitation.isdisjoint(leaves(week_text)), seed

        for icon_set in ("darksky", "pirate"):
            for start, end, mode in (
                *((0, 24, "day"), (0, 24, "hour")),
                *((0, 12, "half"), (12, 24, "half")),
            ):
                is_half = mode == "half"
                icon, text = calculate_day_text(
                    hours[start:end],
                    True,
                    "UTC",
                    "daily" if is_half else mode,
                    icon_set,
                    half_day=is_half,
                )
                assert _icon_fits(text, icon, icon_set), (seed, icon_set, mode)
            for kind, has_lightning in (
                *(("hour", False), ("current", False)),
                ("current", True),
            ):
                text, icon = calculate_text(
                    severe_hour, True, kind, icon_set, lightning_nearby=has_lightning
                )
                assert _icon_fits(text, icon, icon_set), (seed, icon_set, kind)
            # One light day doesn't give a week its icon, one severe day does
            text, icon = calculate_weekly_text(week, "UTC", icon=icon_set)
            assert _icon_fits(text, icon, icon_set, only_severe=True), (seed, icon_set)


ICE = {"precipType": "ice", "iceIntensity": 0.1, "iceAccumulation": 0.1}


@pytest.mark.parametrize(
    ("main", "second", "chance", "expected"),
    [
        pytest.param(("snow", 2.0), ICE, 0.9, ("sleet", "sleet"), id="ice"),
        # Both are severe, so the main type keeps its icon
        pytest.param(("snow", 40.0), ICE, 0.9, ("snow", "heavy-snow"), id="tie"),
        # "Possible light snow and freezing rain" is all only possible
        pytest.param(
            ("snow", 2.0),
            ICE,
            0.15,
            ("partly-cloudy-day", "possible-snow-day"),
            id="possible",
        ),
        # A second type of rain doesn't say how strong it is
        pytest.param(
            ("snow", 2.0),
            {"precipType": "rain", "rainIntensity": 0.1, "liquidAccumulation": 0.1},
            0.9,
            ("snow", "light-snow"),
            id="rain",
        ),
    ],
)
def test_icon_of_two_types(main, second, chance, expected):
    """A day of snow and freezing rain had the icon of the snow while its week had that of
    the freezing rain. Neither what is only possible nor plain rain takes it."""
    kind, amount = main
    hours = make_hours(24, BASE_TIME + 6 * HOUR, precipProbability=chance)
    for hour in hours[:3]:
        hour.update(
            {
                "precipType": kind,
                f"{kind}Intensity": amount,
                f"{kind}Accumulation": amount,
            }
        )
    for hour in hours[3:6]:
        hour.update(second)

    icons = tuple(
        calculate_day_text(hours, True, "UTC", "day", icon_set)[0]
        for icon_set in ("darksky", "pirate")
    )

    assert icons == expected
