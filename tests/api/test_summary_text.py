"""Summary text windows, period names and fallbacks."""

import datetime
import math
from unittest.mock import ANY, MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pirateweather_translations.dynamic_loader import load_translation
from pirateweather_translations.translation import Translation

from API.constants.forecast_const import DATA_DAY, DATA_HOURLY
from API.daily.builder import build_daily_section
from API.hourly.builder import initialize_time_grids
from API.legacy.summary import (
    build_daily_summary,
    build_hourly_summary,
    build_minutely_summary,
)
from API.PirateConditions import join_sentences
from API.PirateDailyText import HourColumns, calculate_day_text
from API.PirateMinutelyText import calculate_minutely_text
from API.PirateText import calculate_text
from API.PirateWeeklyText import calculate_weekly_text
from tests.helpers.text import BASE_TIME, HOUR, make_hour, make_hours

RAIN = {
    "precipType": "rain",
    "rainIntensity": 1.0,
    "liquidAccumulation": 1.0,
    "precipProbability": 0.9,
    "cloudCover": 0.9,
}


def test_daily_summary_night_runs_until_6am():
    """Daily summaries cover 6am to 6am, so rain at 4-6am the next morning must
    be described as overnight. Daily periods have no today-/tomorrow- prefix,
    so a night ending before 6am would merge those hours into the day's morning.
    """
    start = BASE_TIME + 6 * HOUR
    hours = make_hours(22, start, cloudCover=0.9) + make_hours(
        2, start + 22 * HOUR, **RAIN
    )

    assert calculate_day_text(hours, True, "UTC", "day") == (
        "rain",
        ["sentence", ["during", "light-rain", "night"]],
    )


def test_minutely_summary_without_precipitation():
    """A dry hour must say there is no precipitation (keeping the current
    icon) instead of repeating the current conditions as the minutely summary.
    """
    minutes = [
        {"time": BASE_TIME + 60 * i, "precipIntensity": 0.0, "precipType": "none"}
        for i in range(61)
    ]

    assert calculate_minutely_text(minutes, "partly-cloudy-day", "darksky") == (
        ["for-hour", "no-precipitation"],
        "partly-cloudy-day",
    )


@pytest.mark.parametrize(
    ("start_hour", "rain_offset", "expected_period"),
    [
        pytest.param(20, 5, "today-night", id="evening-start-tonight"),
        pytest.param(2, 22, "tomorrow-night", id="night-start-next-night"),
    ],
)
def test_next_24_hours_night_names(start_hour, rain_offset, expected_period):
    """The night after midnight belongs to the evening before it: from an
    evening start it is "tonight", but from a start during the night the
    following night is "tomorrow night". Getting this wrong names the wrong night.
    """
    start = BASE_TIME + start_hour * HOUR
    hours = make_hours(24, start, cloudCover=0.9)
    for hour in hours[rain_offset : rain_offset + 2]:
        hour.update(RAIN)

    assert calculate_day_text(hours, True, "UTC", "hour") == (
        "rain",
        ["sentence", ["during", "light-rain", expected_period]],
    )


def test_minutely_stop_and_return_times():
    """Minutely times must agree: rain in minutes 0-19 that returns at minute 41
    stops in 20 minutes and returns 21 minutes later (not 22).
    """
    minutes = [
        {
            "time": BASE_TIME + 60 * i,
            "precipIntensity": 1.0 if i < 20 or i >= 41 else 0.0,
            "precipType": "rain",
        }
        for i in range(61)
    ]

    text, _ = calculate_minutely_text(minutes, "rain", "darksky")

    assert text == [
        "stopping-then-starting-later",
        "light-rain",
        ["minutes", 20],
        ["minutes", 21],
    ]


def test_minutely_snow_uses_snow_intensity():
    """Snow levels are thresholds in mm/h of snow. A regression compared the
    liquid-equivalent precipIntensity (~0.4 mm/h) against them, so ~4 mm/h of
    snow was summarised as flurries instead of light snow.
    """
    minutes = [
        {
            "time": BASE_TIME + 60 * i,
            "precipIntensity": 0.4,
            "precipType": "snow",
            "rainIntensity": 0.0,
            "snowIntensity": 4.0,
            "sleetIntensity": 0.0,
        }
        for i in range(61)
    ]

    text, _ = calculate_minutely_text(minutes, "snow", "darksky")

    assert text == ["for-hour", "light-snow"]


def test_minutely_summary_falls_back_when_text_fails():
    """If minutely text generation fails, the summary must fall back to the most
    common precipitation text instead of raising and failing the request.
    """
    translation = MagicMock()
    translation.translate.side_effect = ValueError("translation failed")

    assert build_minutely_summary(
        summary_text=True,
        translation=translation,
        minute_items_si=[
            {"time": BASE_TIME, "precipIntensity": 0.0, "precipType": "none"}
        ],
        current_icon="cloudy",
        icon="darksky",
        max_p_chance=[1, 1, 0],
        p_types_text=["None", "Rain"],
        p_types_icon=["none", "rain"],
        logger=MagicMock(),
        loc_tag="test",
    ) == ("Rain", "rain")


@pytest.mark.parametrize("first, second", [("rain", "wind"), ("wind", "rain")])
def test_block_summary_ties_go_to_the_earliest_entry(first, second):
    """Without summary text the hourly and daily block text and icon are the
    most common entries. Picking them from a set
    let a tie be won by whichever value the process's string hash seed put
    first, so API pods returned different block icons for the same request.
    A tie must go to the earliest hour/day; both orders are checked so a
    seed-dependent pick fails one of them.
    """
    entries = [first, second, second, first]

    assert build_hourly_summary(
        summary_text=False,
        translation=MagicMock(),
        hour_list_si=[],
        is_all_night=False,
        tz_name="UTC",
        icon="darksky",
        unit_system="si",
        hour_text_list=entries,
        hour_icon_list=entries,
        time_machine=True,
        base_time_offset_int=0,
        day_array_grib=np.array([0, 24 * HOUR]),
        logger=MagicMock(),
        loc_tag="test",
    ) == (first, first)
    assert build_daily_summary(
        summary_text=False,
        translation=MagicMock(),
        day_list_si=[],
        tz_name="UTC",
        unit_system="si",
        icon="darksky",
        day_text_list=entries,
        day_icon_list=entries,
        time_machine=False,
        logger=MagicMock(),
        loc_tag="test",
    ) == (first, first)


def test_weekly_summary_includes_days_with_a_rain_icon():
    """A day whose daily summary shows rain must appear in the weekly summary,
    even with less rain (0.8 mm) than the weekly accumulation threshold, and
    with a 60% chance it is not "possible" rain however little falls.
    """
    week = [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "partly-cloudy-day",
            "precipType": "none",
            "precipProbability": 0.0,
            "liquidAccumulation": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "rainIntensityMax": 0.0,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "temperatureHigh": 24.0,
        }
        for day in range(8)
    ]
    week[2].update(
        icon="rain",
        precipType="rain",
        precipProbability=0.6,
        liquidAccumulation=0.8,
        rainIntensityMax=0.8,
    )

    text, icon = calculate_weekly_text(week, "UTC")

    # text[2] is the week's temperature trend, which is not under test here.
    assert text[:2] == ["with", ["during", "light-rain", "sunday"]]
    assert icon == "rain"


DRIZZLE = {
    "precipType": "rain",
    "rainIntensity": 0.2,
    "liquidAccumulation": 0.2,
    "precipProbability": 0.9,
    "cloudCover": 0.95,
}


@pytest.mark.parametrize(
    ("wind_hours", "expected"),
    [
        pytest.param(
            range(12, 18),
            [
                "multiple-sentences",
                ["sentence", ["until", "very-light-rain", "evening"]],
                ["sentence", ["during", "light-wind", "evening"]],
            ],
            id="different-periods",
        ),
        pytest.param(
            range(12),
            [
                "sentence",
                ["until", ["and", "very-light-rain", "light-wind"], "evening"],
            ],
            id="same-periods",
        ),
    ],
)
def test_daily_conditions_split_into_sentences(wind_hours, expected):
    """Conditions in different periods must be separate sentences ("Drizzle
    until evening. Breezy in the evening.") rather than one long "and" chain,
    while conditions in exactly the same periods stay joined ("Drizzle and
    breezy until evening.").
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.95)
    for hour in hours[:12]:
        hour.update(DRIZZLE)
    for i in wind_hours:
        hours[i]["windSpeed"] = 8.0

    assert calculate_day_text(hours, True, "UTC", "day")[1] == expected


@pytest.mark.parametrize(
    ("wet_hours", "amounts", "expected"),
    [
        # One wet hour in every period reaches each period's accumulation
        # threshold, but must not read as rain "throughout the day".
        pytest.param(
            [2, 8, 14, 20],
            None,
            ["for-day", ["occasional", "light-rain"]],
            id="occasional",
        ),
        pytest.param(
            [*range(4), *range(10, 14), *range(19, 23)],
            None,
            ["for-day", ["periods-of", "light-rain"]],
            id="periods-of",
        ),
        # Every period is half wet, but rain every other hour isn't all day.
        pytest.param(
            list(range(0, 24, 2)),
            None,
            ["for-day", ["intermittent", "light-rain"]],
            id="intermittent",
        ),
        # One continuous spell that only clips the morning and overnight.
        pytest.param(
            list(range(5, 20)),
            None,
            ["starting-continuing-until", "light-rain", "afternoon", "night"],
            id="single-spell-trimmed",
        ),
        pytest.param(
            list(range(10)),
            [3, 3, 3, 3, 3, 3, 2.5, 1.5, 0.8, 0.3],
            ["during", ["tapering-off", "medium-rain"], "afternoon"],
            id="tapering-off",
        ),
        # Rain that stops abruptly isn't tapering off just because a later
        # shower, too light to be reported, weakens.
        pytest.param(
            [*range(6), 14, 15, 16],
            [3, 3, 3, 3, 3, 3, 0.08, 0.05, 0.03],
            ["during", "medium-rain", "morning"],
            id="abrupt-stop-then-light-shower",
        ),
    ],
)
def test_daily_precipitation_pattern(wet_hours, amounts, expected):
    """For-day must only be used when precipitation lasts all day; showers
    through the day are occasional, periods of, or intermittent precipitation,
    and rain that weakens and stops is "tapering off" rather than "until".
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.95)
    for i, hour_idx in enumerate(wet_hours):
        amount = amounts[i] if amounts else 1.0
        hours[hour_idx].update(
            precipType="rain",
            rainIntensity=amount,
            liquidAccumulation=amount,
            precipProbability=0.9,
        )

    summary = calculate_day_text(hours, True, "UTC", "day")[1]

    # summary[1] is the precipitation sentence; an amount sentence may follow
    if summary[0] == "multiple-sentences":
        summary = summary[1]
    assert summary == ["sentence", expected]


@pytest.mark.parametrize(
    ("wet_hours", "amounts", "pops", "expected"),
    [
        # Light rain from 11am to 3am that is only likely from 1am: the
        # unlikely hours must not stretch the 1-3am rain across the day.
        pytest.param(
            list(range(5, 22)),
            [0.3] * 17,
            [0.1] * 14 + [0.6] * 3,
            ["during", "very-light-rain", "night"],
            id="likely-only-overnight",
        ),
        # Rain that is only possible isn't "possible rain tapering off".
        pytest.param(
            list(range(10)),
            [3, 3, 3, 3, 3, 3, 2.5, 1.5, 0.8, 0.3],
            [0.15] * 10,
            ["until", "possible-medium-rain", "evening"],
            id="possible-not-tapering",
        ),
        # Nor is it "possible occasional rain".
        pytest.param(
            [2, 8, 14, 20],
            [1.0] * 4,
            [0.15] * 4,
            ["for-day", "possible-light-rain"],
            id="possible-not-occasional",
        ),
    ],
)
def test_daily_precipitation_follows_chance(wet_hours, amounts, pops, expected):
    """Precipitation periods must come from the hours where it is likely, so a
    model's long tail of unlikely light rain (common in the Canadian models)
    doesn't turn a short likely spell into all-day rain. With no likely
    precipitation the summary falls back to "possible" precipitation, which
    must not be described as tapering off or occasional.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.95)
    for hour_idx, amount, pop in zip(wet_hours, amounts, pops, strict=True):
        hours[hour_idx].update(
            precipType="rain",
            rainIntensity=amount,
            liquidAccumulation=amount,
            precipProbability=pop,
        )

    assert calculate_day_text(hours, True, "UTC", "day")[1] == ["sentence", expected]


@pytest.mark.parametrize(
    ("conditions", "wet_hours", "rain_intensity", "expected"),
    [
        pytest.param(
            {"windSpeed": 12.0},
            [2, 8, 14, 20],
            1.0,
            (
                "wind",
                [
                    "sentence",
                    ["for-day", ["and", "possible-light-rain", "medium-wind"]],
                ],
            ),
            id="windy",
        ),
        # All-day haze with a low chance of drizzle every hour (seen over
        # Delhi): the unlikely drizzle must not hide the haze.
        pytest.param(
            {"windSpeed": 1.0, "visibility": 4000, "dewPoint": 10.0},
            list(range(24)),
            0.05,
            (
                "fog",
                [
                    "sentence",
                    ["for-day", ["and", "possible-very-light-rain", "haze"]],
                ],
            ),
            id="hazy",
        ),
    ],
)
def test_possible_precipitation_day_keeps_other_conditions(
    conditions, wet_hours, rain_intensity, expected
):
    """A day of only possible rain used to get the cloud icon (the Dark Sky
    set has no "possible" precipitation icons) even when wind or haze was in
    the summary, and any unlikely drizzle in a period stopped its haze being
    reported at all. The other condition must be described and give the icon.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.4, **conditions)
    for hour_idx in wet_hours:
        hours[hour_idx].update(
            precipType="rain",
            rainIntensity=rain_intensity,
            liquidAccumulation=rain_intensity,
            precipProbability=0.15,
        )

    assert calculate_day_text(hours, True, "UTC", "day") == expected


@pytest.mark.parametrize(
    ("chance", "expected", "expected_icon"),
    [
        pytest.param(0.9, ["during", "light-snow", "night"], "snow", id="likely"),
        # Only possible snow doesn't push out mist that is there
        pytest.param(0.1, ["during", "mist", "evening"], "fog", id="possible"),
    ],
)
def test_daily_summary_keeps_precipitation_that_comes_last(
    chance, expected, expected_icon
):
    """Only two conditions fit, and the earliest used to win: a windy afternoon and
    a misty evening left the overnight snow out of the summary.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour in hours[6:12]:
        hour["windSpeed"] = 8.0
    for hour in hours[12:18]:
        hour.update(windSpeed=2.0, visibility=3000, dewPoint=21.0)
    for hour in hours[18:]:
        hour.update(
            precipType="snow",
            snowIntensity=3.0,
            snowAccumulation=1.0,
            precipProbability=chance,
        )

    icon, text = calculate_day_text(hours, True, "UTC", "day")

    assert text == [
        "multiple-sentences",
        ["sentence", ["during", "light-wind", "afternoon"]],
        ["sentence", expected],
    ]
    assert icon == expected_icon


@pytest.mark.parametrize(
    ("snow_mm", "expected"),
    [
        pytest.param(0.5, "light-rain", id="trace-of-snow"),
        pytest.param(3.0, ["and", "light-rain", "medium-snow"], id="enough-snow"),
    ],
)
def test_daily_summary_leaves_out_traces_of_a_second_type(snow_mm, expected):
    """A period only mentions precipitation from 0.2 mm of rain or 2.5 mm of snow,
    but once a day had rain any trace of snow made it "Light rain and snow".
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour in hours[1:6]:
        hour.update(
            precipType="rain",
            rainIntensity=1.0,
            liquidAccumulation=1.0,
            precipProbability=0.9,
        )
    hours[0].update(
        precipType="snow",
        snowIntensity=snow_mm,
        snowAccumulation=snow_mm,
        precipProbability=0.9,
    )

    assert calculate_day_text(hours, True, "UTC", "day")[1] == [
        "sentence",
        ["during", expected, "morning"],
    ]


@pytest.mark.parametrize(
    ("hour_index", "missing", "expected_amount"),
    [
        pytest.param(22, {"snowAccumulation": math.nan}, 20, id="another-type"),
        pytest.param(22, {"liquidAccumulation": math.nan}, 20, id="unlikely-hour"),
        pytest.param(4, {"liquidAccumulation": math.nan}, 19, id="rainy-hour"),
    ],
)
def test_daily_rain_with_a_missing_amount_in_one_hour(
    hour_index, missing, expected_amount
):
    """One missing amount must neither hide the rest of the day's rain nor its expected
    amount: it counts as none.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour in hours[:20]:
        hour.update(
            precipType="rain",
            rainIntensity=1.0,
            liquidAccumulation=1.0,
            precipProbability=0.9,
        )
    hours[hour_index].update(missing)

    _, text = calculate_day_text(hours, True, "UTC", "day")

    assert "light-rain" in str(text)
    amount = ["of-expected", ["millimeters", expected_amount], "medium-rain"]
    assert text[-1] == ["sentence", amount]


FOG_HOURS = {"windSpeed": 1.0, "visibility": 200, "dewPoint": 21.5}
MIST_HOURS = {"windSpeed": 1.0, "visibility": 3000, "dewPoint": 21.0}
BREEZY_HOURS = {"windSpeed": 8.0}
VIOLENT_HOURS = {"windSpeed": 30.0}


def _rain(rate, chance=0.9):
    return {
        "precipType": "rain",
        "rainIntensity": rate,
        "liquidAccumulation": rate,
        "precipProbability": chance,
    }


@pytest.mark.parametrize(
    ("morning", "afternoon", "evening", "left_out"),
    [
        # Rain stays, and of the other two the one that matters more
        pytest.param(MIST_HOURS, VIOLENT_HOURS, _rain(0.1), "mist", id="violent-wind"),
        pytest.param(BREEZY_HOURS, FOG_HOURS, _rain(0.5), "light-wind", id="fog"),
        pytest.param(_rain(0.5), BREEZY_HOURS, FOG_HOURS, "light-wind", id="fog-last"),
        pytest.param(BREEZY_HOURS, MIST_HOURS, _rain(5.0), "mist", id="tie-is-earlier"),
        # Light rain gives way when both others are severe, stronger rain doesn't
        pytest.param(FOG_HOURS, VIOLENT_HOURS, _rain(0.5), "light-rain", id="light"),
        pytest.param(FOG_HOURS, VIOLENT_HOURS, _rain(5.0), None, id="all-severe"),
        # So does precipitation that is only possible
        pytest.param(
            _rain(0.5, 0.1), MIST_HOURS, VIOLENT_HOURS, "mist", id="possible-rain"
        ),
    ],
)
def test_three_conditions_keep_the_ones_that_matter(
    morning, afternoon, evening, left_out
):
    """A summary fits two conditions. Picking the two that start first left out
    snow, and always keeping the precipitation left out "very windy" for drizzle.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for start, values in ((0, morning), (6, afternoon), (12, evening)):
        for hour in hours[start : start + 6]:
            hour.update(values)

    _, text = calculate_day_text(hours, True, "UTC", "day")

    names = ("mist", "fog", "light-wind", "heavy-wind", "light-rain", "medium-rain")
    if left_out is None:
        assert sum(f"'{name}'" in str(text) for name in names) >= 3
    else:
        assert f"'{left_out}'" not in str(text)
        assert text[0] == "multiple-sentences"


def test_light_rain_with_certain_storms_is_severe():
    """Light rain gives way to fog and very strong wind, but not with thunderstorms
    in part of it: those are severe even though the rain is light.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour in hours[:6]:
        hour.update(FOG_HOURS)
    for hour in hours[6:18]:
        hour.update(_rain(0.5))
    for hour in hours[8:11]:
        hour.update(cape=3800, liftedIndex=-8.0, kIndex=41.0)
    for hour in hours[18:]:
        hour.update(VIOLENT_HOURS)

    _, text = calculate_day_text(hours, True, "UTC", "day")

    for name in ("fog", "light-rain", "thunderstorm", "heavy-wind"):
        assert f"'{name}'" in str(text)


def test_rain_visibility_does_not_make_mist_fog():
    """Fog, mist or haze is classified from the foggy hours only. A rainy
    hour's 500 m visibility paired with a mist hour's 1 degree spread used to
    turn "rain and mist" into "rain and fog", though no hour was foggy.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.4, windSpeed=1.0)
    for hour in hours[:3]:
        hour.update(
            precipType="rain",
            rainIntensity=2.0,
            liquidAccumulation=2.0,
            precipProbability=0.9,
            visibility=500,
            dewPoint=10.0,
        )
    for hour in hours[3:6]:
        hour.update(visibility=4000, dewPoint=21.0)

    assert calculate_day_text(hours, True, "UTC", "day")[1] == [
        "sentence",
        ["during", ["and", "light-rain", "mist"], "morning"],
    ]


@pytest.mark.parametrize(
    ("foggy_hours", "expected"),
    [
        pytest.param((), "mist", id="no-foggy-hour"),
        pytest.param((14,), "fog", id="one-foggy-hour"),
    ],
)
def test_daily_visibility_word_comes_from_an_hour(foggy_hours, expected):
    """The lowest visibility of one hour and the smallest dew point spread of
    another were classified together, so a misty night (800 m but 2.5 degrees of
    spread, then 1.5 km with 1 degree) read "Foggy" with no foggy hour in it.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR, windSpeed=1.0)
    for i in range(12, 18):
        hours[i].update(
            {"visibility": 800, "dewPoint": 19.5}
            if i % 2
            else {"visibility": 1500, "dewPoint": 21.0}
        )
    for i in foggy_hours:
        hours[i].update(visibility=500, dewPoint=21.0)

    assert calculate_day_text(hours, True, "UTC", "day")[1] == [
        "sentence",
        ["during", expected, "evening"],
    ]


@pytest.mark.parametrize(
    ("base", "severe", "severe_hours", "expected"),
    [
        pytest.param(
            {"windSpeed": 7.0},
            {"windSpeed": 25.0},
            (7, 8),
            [
                ["for-day", ["and", "light-clouds", "light-wind"]],
                ["during", "heavy-wind", "afternoon"],
            ],
            id="two-hours-of-violent-wind",
        ),
        # 10:00-14:00, two hours on each side of noon
        pytest.param(
            {"windSpeed": 7.0},
            {"windSpeed": 12.0},
            (4, 5, 6, 7),
            [["for-day", ["and", "light-clouds", "medium-wind"]]],
            id="windy-across-noon",
        ),
        pytest.param(
            {"windSpeed": 1.0, "visibility": 3000, "dewPoint": 21.0},
            {"visibility": 200},
            (4, 5, 6, 7),
            [["for-day", "fog"]],
            id="dense-fog-across-noon",
        ),
        pytest.param(
            {"windSpeed": 1.0, "visibility": 3000, "dewPoint": 21.0},
            {"visibility": 100},
            (1, 2),
            [["for-day", "fog"]],
            id="two-hours-of-dense-fog",
        ),
    ],
)
def test_short_severe_wind_or_fog_sets_the_word(base, severe, severe_hours, expected):
    """A dangerous spell keeps its word however short it is, and whichever periods
    of the day it falls in. Very strong wind doesn't lend its word to the rest."""
    hours = make_hours(24, BASE_TIME + 6 * HOUR, **base)
    for i in severe_hours:
        hours[i].update(severe)

    assert calculate_day_text(hours, True, "UTC", "day")[1] == join_sentences(expected)


@pytest.mark.parametrize(
    ("cloud_cover", "expected"),
    [
        # HRRR/HRDPS-style two-hour dip must not turn an overcast day into
        # "clearing" or "becoming".
        pytest.param(
            [100] * 7 + [0, 14] + [100] * 15,
            ["for-day", "heavy-clouds"],
            id="model-spike-ignored",
        ),
        # A quick drop that then holds is a step change, not "clearing".
        pytest.param(
            [75] * 6 + [15, 13, 20] * 6,
            ["during", ["becoming", "medium-clouds", "very-light-clouds"], "afternoon"],
            id="step-change-becoming",
        ),
        # A steady rise over most of the day is "increasing clouds".
        pytest.param(
            [5, 10, 15, 25, 30, 40, 50, 55, 65, 70, 80, 90] + [95] * 12,
            ["until", "increasing", "evening"],
            id="gradual-increasing",
        ),
        # Mostly cloudy for 18 of 24 hours, partly cloudy in the morning.
        pytest.param(
            [60] * 6 + [70] * 18,
            ["for-day", ["generally", "medium-clouds"]],
            id="generally",
        ),
        pytest.param(
            [60] * 12 + [70] * 12,
            ["for-day", ["to", "light-clouds", "medium-clouds"]],
            id="to",
        ),
        # One missing hour must not turn its whole period clear; the period
        # uses the hours it has.
        pytest.param(
            [math.nan] + [70] * 23,
            ["for-day", "medium-clouds"],
            id="one-hour-missing",
        ),
        # With no cloud cover at all the day is described as clear.
        pytest.param([math.nan] * 24, ["for-day", "clear"], id="all-missing"),
    ],
)
def test_daily_cloud_cover_wording(cloud_cover, expected):
    """Cloud transitions must come from sustained changes in the smoothed
    hourly cloud cover, so short model spikes don't produce clearing or
    becoming text, and quick step changes aren't described as trends. Cloud
    split between two neighbouring levels is "generally X" or "X to Y" rather
    than one level with a time phrase.
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour, cover in zip(hours, cloud_cover, strict=True):
        hour["cloudCover"] = cover / 100

    assert calculate_day_text(hours, True, "UTC", "day")[1] == ["sentence", expected]


def test_weekly_lists_days_and_steady_highs():
    """Three or more separate groups of rainy days must use "list" rather than
    nested "and"s, and highs within a few degrees all week are "steady around"
    their mean rather than an arbitrary peak or valley.
    """
    highs = [12.0, 13.0, 12.0, 14.0, 13.0, 12.0, 13.0, 12.0]
    week = [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "partly-cloudy-day",
            "precipType": "none",
            "precipProbability": 0.0,
            "liquidAccumulation": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "rainIntensityMax": 0.0,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "temperatureHigh": highs[day],
        }
        for day in range(8)
    ]
    for day in (0, 1, 2, 4, 6):
        week[day].update(
            icon="rain",
            precipType="rain",
            precipProbability=0.8,
            liquidAccumulation=5.0,
            rainIntensityMax=3.0,
        )

    text, _ = calculate_weekly_text(week, "UTC")

    assert text == [
        "with",
        [
            "during",
            "medium-rain",
            ["list", ["through", "today", "sunday"], "tuesday", "thursday"],
        ],
        ["temperatures-steady", ["celsius", 13]],
    ]


def _dry_week(conditions, *, highs=None):
    """A week without precipitation; conditions maps a day index to its summary."""
    return [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "clear-day",
            "precipType": "none",
            "precipProbability": 0.0,
            "liquidAccumulation": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "rainIntensityMax": 0.0,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "temperatureHigh": 20.0 if highs is None else highs[day],
            "summaryText": ["sentence", conditions.get(day, ["for-day", "clear"])],
        }
        for day in range(8)
    ]


MIST = ["during", "mist", "morning"]
FOG = ["during", "fog", "morning"]
BREEZY = ["during", "light-wind", "afternoon"]
WINDY = ["during", "medium-wind", "afternoon"]


@pytest.mark.parametrize(
    ("conditions", "expected"),
    [
        pytest.param({}, [["for-week", "no-precipitation"]], id="clear"),
        pytest.param({3: MIST}, [["for-week", "no-precipitation"]], id="one-day"),
        # Severe conditions are named from one day
        pytest.param({3: FOG}, [["during", "fog", "monday"]], id="one-foggy-day"),
        # BASE_TIME is a Friday, so day 2 is Sunday
        pytest.param(
            {0: MIST, 1: MIST, 2: MIST},
            [["during", "mist", ["through", "today", "sunday"]]],
            id="named-from-the-summary-not-the-icon",
        ),
        pytest.param(
            {3: MIST, 5: FOG},
            [
                ["during", "mist", ["and", "monday", "wednesday"]],
                ["during", "fog", "wednesday"],
            ],
            id="each-word-on-its-days",
        ),
        pytest.param(
            {1: BREEZY, 2: BREEZY},
            [["over-weekend", "light-wind"]],
            id="over-the-weekend",
        ),
        pytest.param(
            dict.fromkeys(range(8), BREEZY),
            [["for-week", "light-wind"]],
            id="whole-week",
        ),
        # In the order of the daily summary: the whole window, then earliest, then
        # visibility ahead of wind
        pytest.param(
            {0: FOG, 1: FOG, **dict.fromkeys(range(8), BREEZY)},
            [["for-week", "light-wind"]],
            id="whole-week-beats-visibility",
        ),
        pytest.param(
            {2: BREEZY, 3: BREEZY, 4: FOG, 5: FOG},
            [
                ["during", "light-wind", ["and", "sunday", "monday"]],
                ["during", "fog", ["and", "tuesday", "wednesday"]],
            ],
            id="earliest-start-before-visibility",
        ),
        pytest.param(
            {2: ["multiple-sentences", FOG, WINDY], 3: WINDY, 5: FOG},
            [
                ["during", "fog", ["and", "sunday", "wednesday"]],
                ["during", "medium-wind", ["and", "sunday", "monday"]],
            ],
            id="same-start-visibility-first",
        ),
    ],
)
def test_dry_week_mentions_notable_conditions(conditions, expected):
    """A dry week always read "No precipitation throughout the week", even with
    three days of fog. It should lead with a condition lasting at least two days,
    ranked like the daily summary and named from the days' summaries: every Dark
    Sky visibility icon is "fog", which would turn misty days into a foggy week.
    """
    text, _ = calculate_weekly_text(_dry_week(conditions), "UTC")

    assert _sentences(text) == expected


RAINY_DAY = {
    "precipType": "rain",
    "precipProbability": 0.8,
    "liquidAccumulation": 5.0,
    "rainIntensityMax": 1.0,
}


@pytest.mark.parametrize(
    ("days", "expected", "expected_icon"),
    [
        # Rain at 01:00-05:00 on Monday is "overnight" in Sunday's summary, but in
        # Monday's midnight-to-midnight totals. Sunday's icon is the wind's.
        pytest.param(
            {
                2: {
                    "icon": "wind",
                    "summaryText": [
                        "multiple-sentences",
                        ["for-day", "light-wind"],
                        ["during", "light-rain", "night"],
                    ],
                },
                3: {**RAINY_DAY, "summaryText": ["for-day", "clear"]},
                5: {
                    **RAINY_DAY,
                    "icon": "rain",
                    "summaryText": ["for-day", "light-rain"],
                },
            },
            ["during", "light-rain", ["and", "sunday", "wednesday"]],
            "rain",
            id="overnight-rain-stays-on-its-day",
        ),
        # The only rain falls outside its day's totals, so the words come from the
        # summary.
        pytest.param(
            {2: {"icon": "rain", "summaryText": ["during", "heavy-rain", "night"]}},
            ["during", "heavy-rain", "sunday"],
            "rain",
            id="words-from-the-summary",
        ),
        pytest.param(
            {
                day: {
                    **RAINY_DAY,
                    "summaryText": ["for-day", ["and", "possible-light-rain", "fog"]],
                }
                for day in (2, 5)
            },
            [
                "during",
                ["and", "possible-light-rain", "fog"],
                ["and", "sunday", "wednesday"],
            ],
            ANY,
            id="only-possible",
        ),
        # The expected amount and the second type don't set the words
        pytest.param(
            {
                2: {
                    "icon": "snow",
                    "summaryText": [
                        "multiple-sentences",
                        ["during", ["and", "light-snow", "medium-rain"], "night"],
                        ["of-expected", ["centimeters", 2], "medium-snow"],
                    ],
                }
            },
            ["during", "light-snow", "sunday"],
            "snow",
            id="words-from-the-main-type",
        ),
        # With a windy day's icon, the week's still matches its words
        pytest.param(
            {2: {"icon": "wind", "summaryText": ["during", "heavy-snow", "night"]}},
            ["during", "heavy-snow", "sunday"],
            "snow",
            id="icon-from-the-words",
        ),
        # A missing rate is not a weak one: the summary's word, or neither
        # light nor heavy without a summary
        pytest.param(
            {
                2: {
                    **RAINY_DAY,
                    "icon": "rain",
                    "rainIntensityMax": math.nan,
                    "summaryText": ["for-day", "heavy-rain"],
                }
            },
            ["during", "heavy-rain", "sunday"],
            "rain",
            id="missing-rate",
        ),
        pytest.param(
            {
                2: {
                    **RAINY_DAY,
                    "icon": "rain",
                    "rainIntensityMax": math.nan,
                    "summaryText": None,
                }
            },
            ["during", "medium-rain", "sunday"],
            "rain",
            id="missing-rate-and-summary",
        ),
        # A missing ice rate doesn't matter to a week of rain: the other day's
        # rate still counts, though that day has no summary
        pytest.param(
            {
                2: {
                    **RAINY_DAY,
                    "icon": "rain",
                    "iceIntensityMax": math.nan,
                    "summaryText": ["for-day", "light-rain"],
                },
                5: {
                    **RAINY_DAY,
                    "icon": "rain",
                    "rainIntensityMax": 12.0,
                    "summaryText": None,
                },
            },
            ["during", "heavy-rain", ["and", "sunday", "wednesday"]],
            "rain",
            id="missing-rate-of-another-type",
        ),
        # A day whose text generation failed is judged by its icon and totals
        pytest.param(
            {2: {**RAINY_DAY, "icon": "rain", "summaryText": None}},
            ["during", "light-rain", "sunday"],
            "rain",
            id="day-without-a-summary",
        ),
        pytest.param(
            {5: {**RAINY_DAY, "summaryText": None}},
            ["during", "light-rain", "wednesday"],
            "rain",
            id="day-without-a-summary-by-its-totals",
        ),
        # Certain storms make the day certain, however light its rain is
        pytest.param(
            {
                2: {
                    **RAINY_DAY,
                    "liquidAccumulation": 0.3,
                    "summaryText": [
                        "accompanied-by",
                        ["for-day", "possible-light-rain"],
                        ["during", "thunderstorm", "afternoon"],
                    ],
                },
                5: {**RAINY_DAY, "icon": "rain", "summaryText": "light-rain"},
            },
            ["during", ANY, ["and", "sunday", "wednesday"]],
            ANY,
            id="possible-rain-with-certain-storms",
        ),
        # Totals no summary mentions are reported, but not as certain
        pytest.param(
            {2: {**RAINY_DAY, "summaryText": ["for-day", "clear"]}},
            ["during", "possible-light-rain", "sunday"],
            "clear-day",
            id="totals-without-any-summary",
        ),
    ],
)
def test_week_names_the_days_whose_summary_has_precipitation(
    days, expected, expected_icon
):
    """The week read "Light rain on Monday" above a Monday that said "Clear", left
    out rainy days with a wind icon, and dropped the "possible" of every day.
    """
    week = _dry_week({})
    for day, values in days.items():
        week[day].update(values)

    text, icon = calculate_weekly_text(week, "UTC")

    assert _sentences(text) == [expected]
    assert icon == expected_icon


def test_dry_week_condition_icon_follows_the_icon_set():
    """The week's icon must match its text, using each set's icons (the Dark Sky
    set has no mist or breezy icon)."""
    misty = _dry_week({0: MIST, 1: MIST})
    breezy = _dry_week({0: BREEZY, 1: BREEZY})

    assert calculate_weekly_text(misty, "UTC", icon="darksky")[1] == "fog"
    assert calculate_weekly_text(misty, "UTC", icon="pirate")[1] == "mist"
    assert calculate_weekly_text(breezy, "UTC", icon="darksky")[1] == "wind"
    assert calculate_weekly_text(breezy, "UTC", icon="pirate")[1] == "breezy"


@pytest.mark.parametrize("start_hour", [13, 19, 23])
def test_rest_of_today_is_not_throughout_the_day(start_hour):
    """Today's summary only covers the hours left. Rain filling them can't be
    "throughout the day", which would claim hours the summary no longer looks at.
    """
    # Light enough not to add an "expected" sentence
    rain = RAIN | {"liquidAccumulation": 0.5, "windSpeed": 1.0}
    hours = make_hours(30 - start_hour, BASE_TIME + start_hour * HOUR, **rain)

    _, text = calculate_day_text(hours, True, "UTC", "day", partial_day=True)

    # ["sentence", ["for-rest-of-day", <rain text>]]
    assert text[1][0] == "for-rest-of-day"


SNOW = {
    "precipType": "snow",
    "snowIntensity": 1.5,
    "snowAccumulation": 4.5,
    "precipProbability": 0.9,
    "cloudCover": 1.0,
    "temperature": -3.0,
    "dewPoint": -5.0,
    "visibility": 3000,
}


def test_single_day_daily_summary_runs_midnight_to_midnight():
    """A Time Machine or future-date day (#711) has its totals from midnight to
    midnight, but its text and icon came from the forecast's 6am-6am window:
    snow from midnight to 6am was in the day's snowAccumulation while the
    summary read "Mostly cloudy". The window must also stop at midnight, not
    describe the next day's 00:00 grid row (rain here).
    """
    times = np.arange(25) * HOUR
    InterPhour = np.zeros((len(times), max(DATA_HOURLY.values()) + 1))
    InterPhour[:, DATA_HOURLY["time"]] = times
    InterPhour[:, DATA_HOURLY["cloud"]] = 0.8
    InterPhour[:, DATA_HOURLY["prob"]] = 0.05
    InterPhour[:, DATA_HOURLY["vis"]] = 16000
    InterPhour[:, DATA_HOURLY["temp"]] = -3.0
    InterPhour[:, DATA_HOURLY["dew"]] = -5.0
    snow = slice(0, 6)
    InterPhour[snow, DATA_HOURLY["type"]] = 1
    InterPhour[snow, DATA_HOURLY["snow_intensity"]] = 1.5
    InterPhour[snow, DATA_HOURLY["intensity"]] = 1.5
    InterPhour[snow, DATA_HOURLY["snow"]] = 4.5
    InterPhour[snow, DATA_HOURLY["prob"]] = 0.9
    InterPhour[snow, DATA_HOURLY["cloud"]] = 1.0
    InterPhour[24, DATA_HOURLY["type"]] = 4
    InterPhour[24, DATA_HOURLY["rain_intensity"]] = 4.0
    InterPhour[24, DATA_HOURLY["rain"]] = 4.0
    InterPhour[24, DATA_HOURLY["prob"]] = 0.9
    precip_types = ["snow"] * 6 + ["none"] * 18 + ["rain"]
    # The grid's last row is the next day's (calculate_time_indexing)
    day_index = (times >= 24 * HOUR).astype(int)

    result = build_daily_section(
        InterPhour=InterPhour,
        hourlyDayIndex=day_index,
        hourlyDay6amIndex=day_index,
        hourlyHalfDayIndex=day_index,
        hourlyHalfNightIndex=day_index,
        hourlyHighIndex=day_index,
        hourlyLowIndex=day_index,
        daily_days=1,
        prepAccumUnit=1.0,
        prepIntensityUnit=1.0,
        windUnit=1.0,
        visUnits=1.0,
        tempUnits=1.0,
        extraVars=[],
        summaryText=True,
        translation=Translation(load_translation("en")),
        is_all_night=False,
        is_all_day=False,
        tz_name="UTC",
        icon="darksky",
        unitSystem="si",
        version=2,
        timeMachine=True,
        tmExtra=False,
        day_array_grib=np.array([0, 24 * HOUR]),
        day_array_6am_grib=np.array([6 * HOUR, 30 * HOUR]),
        day_array_6pm_grib=np.array([18 * HOUR]),
        InterSday=np.zeros((2, max(DATA_DAY.values()) + 1)),
        hourList_si=[{"time": int(time)} for time in times],
        pTypeMap=np.array(["none", "snow", "ice", "sleet", "rain", "mixed"]),
        pTextMap=np.array(["None", "Snow", "Ice", "Sleet", "Rain", "Mixed"]),
        logger=MagicMock(),
        loc_tag="test",
        include_day_night=False,
        hour_columns=HourColumns.from_interphour(InterPhour, times, precip_types),
        singleDay=True,
    )

    day = result.day_list[0]
    assert day["summary"].startswith("Light snow overnight.")
    assert "rain" not in day["summary"].lower()
    assert day["icon"] == "snow"


@pytest.mark.parametrize(
    "tz_name, day, rain_from_day_end, rain_in_day",
    [
        # The grid's extra row is the next day's 00:00.
        pytest.param("UTC", (2021, 1, 1), 0, False, id="24-hour-day"),
        # Spring forward: the day has 23 hours, so the grid's last two rows
        # are the next day's.
        pytest.param("America/Toronto", (2026, 3, 8), 0, False, id="23-hour-day"),
        # Fall back: the day has 25 hours, so the grid's last row is its 23:00.
        pytest.param("America/Toronto", (2026, 11, 1), -1, True, id="25-hour-day"),
    ],
)
def test_single_day_hourly_summary_is_the_forecast_sentence(
    tz_name, day, rain_from_day_end, rain_in_day
):
    """A Time Machine or future-date hourly.summary (#711) was the most common
    hourly title ("Mostly Cloudy"), leaving out a night of snow. It must be the
    forecast's 24-hour summary sentence, over the requested day from local
    midnight (not from the requested hour), and without the next-24-hours
    names relative to now: "tonight" is wrong for a date last year. The day
    ends at the next local midnight, so a fixed 24 rows described the next
    day's 00:00 on a 23-hour day and left out 23:00 on a 25-hour day.
    """
    local_tz = ZoneInfo(tz_name)
    base_day = datetime.datetime(*day, tzinfo=local_tz)
    # The single-day grid and day boundaries prepare_initial_request builds
    grid = initialize_time_grids(
        base_time=base_day,
        base_day=base_day,
        daily_days=1,
        daily_day_hours=1,
        local_tz=local_tz,
    )
    hour_array_grib, day_array_grib = grid[5], grid[7]
    rain_start = day_array_grib[1] + rain_from_day_end * HOUR
    hours = []
    for time in hour_array_grib:
        hour = make_hour(int(time), cloudCover=0.8, temperature=-3.0)
        local_hour = datetime.datetime.fromtimestamp(int(time), local_tz).hour
        if time < day_array_grib[1] and local_hour < 6:
            hour.update(SNOW)
        if time >= rain_start:
            hour.update(RAIN)
        hours.append(hour)

    text, icon = build_hourly_summary(
        summary_text=True,
        translation=Translation(load_translation("en")),
        hour_list_si=hours,
        is_all_night=False,
        tz_name=tz_name,
        icon="darksky",
        unit_system="si",
        hour_text_list=["Mostly Cloudy"] * len(hours),
        hour_icon_list=["partly-cloudy-day"] * len(hours),
        time_machine=True,
        base_time_offset_int=12,
        day_array_grib=day_array_grib,
        logger=MagicMock(),
        loc_tag="test",
    )

    assert text.startswith("Light snow")
    assert "tonight" not in text.lower()
    assert ("rain" in text.lower()) == rain_in_day
    assert icon == "snow"


LIKELY_RAIN = {"precipType": "rain", "precipProbability": 0.9}
LIGHT_RAIN = {**LIKELY_RAIN, "rainIntensity": 1.0, "liquidAccumulation": 1.0}
DRIZZLE = {**LIKELY_RAIN, "rainIntensity": 0.1, "liquidAccumulation": 0.1}
DENSE_FOG = {"windSpeed": 1.0, "visibility": 50, "dewPoint": 22.0}


@pytest.mark.parametrize(
    ("kind", "conditions", "expected", "expected_icon"),
    [
        # Without a type the rain was left out and the icon was NaN
        pytest.param(
            "current",
            {"precipType": math.nan, "rainIntensity": 3.0},
            "medium-precipitation",
            "rain",
            id="missing-type",
        ),
        # The missing sky became part of the text, which then couldn't be translated
        pytest.param(
            "hour",
            {"windSpeed": 12.0, "cloudCover": math.nan},
            "medium-wind",
            "wind",
            id="missing-cloud-cover",
        ),
        # The day takes the air as saturated then, the hour said nothing of the fog
        pytest.param(
            "hour",
            DENSE_FOG | {"dewPoint": math.nan},
            "fog",
            "fog",
            id="missing-dew-point",
        ),
        # Past dates file freezing rain under the rain rate: the ice storms of Dallas,
        # Montreal and Ottawa read "Overcast"
        pytest.param(
            "current",
            {"precipType": "ice", "rainIntensity": 0.29, "cloudCover": 1.0},
            "very-light-freezing-rain",
            "sleet",
            id="freezing-rain-with-a-rain-rate",
        ),
        # The rain gave the icon of an hour with a hurricane's wind
        pytest.param(
            "hour",
            LIGHT_RAIN | {"windSpeed": 20.0},
            ["and", "light-rain", "heavy-wind"],
            "wind",
            id="icon-of-the-most-serious",
        ),
        # Hurricane Ian at Fort Myers read "windy" like any blustery day
        pytest.param(
            "hour",
            {"windSpeed": 14.0, "windGust": 36.0},
            ["and", "heavy-wind", "light-clouds"],
            "wind",
            id="violent-gusts",
        ),
        # The flood of Dubai read "Thunderstorms"
        pytest.param(
            "hour",
            LIKELY_RAIN
            | {"rainIntensity": 30.0, "liquidAccumulation": 30.0, "cape": 5000},
            ["and", "thunderstorm", "heavy-rain"],
            "thunderstorm",
            id="heavy-rain-beside-a-storm",
        ),
        # 50 m of visibility read "Possible Drizzle"
        pytest.param(
            "hour",
            DRIZZLE | DENSE_FOG | {"precipProbability": 0.1},
            ["and", "possible-very-light-rain", "fog"],
            "fog",
            id="fog-beside-possible-drizzle",
        ),
        pytest.param(
            "hour",
            DRIZZLE | DENSE_FOG | {"precipProbability": 0.1, "visibility": 3000},
            "possible-very-light-rain",
            "fog",
            id="no-mist-beside-possible-drizzle",
        ),
        # Wind hid haze and smoke, and a thunderstorm hid very strong wind
        pytest.param(
            "hour",
            {"windSpeed": 20.0, "visibility": 3000, "dewPoint": 10.0},
            ["and", "haze", "heavy-wind"],
            "wind",
            id="haze-and-wind",
        ),
        pytest.param(
            "hour",
            LIGHT_RAIN | {"windSpeed": 20.0, "cape": 5000},
            ["and", "thunderstorm", "heavy-wind"],
            "thunderstorm",
            id="storm-and-wind",
        ),
    ],
)
def test_what_an_hour_says(kind, conditions, expected, expected_icon):
    """Real hours that left out what mattered, or had words that couldn't be translated.
    Each case names what it read before."""
    hour = make_hour(**conditions)

    assert calculate_text(hour, True, kind) == (expected, expected_icon)


def _ice(precip_type, amount, chance):
    return {
        "precipType": precip_type,
        "iceIntensity": amount,
        "iceAccumulation": amount,
        "precipProbability": chance,
    }


def _sentences(text):
    """The sentences of a summary, without the temperatures that follow a week's last."""
    if text[0] == "multiple-sentences":
        return [sentence for part in text[1:] for sentence in _sentences(part)]
    if text[0] == "sentence":
        return _sentences(text[1])
    return [text[1] if text[0] == "with" else text]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # One hour of 12 m/s in the morning made a breezy evening "windy"
        pytest.param(
            [(2, 3, {"windSpeed": 12.0}), (12, 18, {"windSpeed": 7.0})],
            [["during", "light-wind", "evening"]],
            id="wind-of-the-parts-it-names",
        ),
        # Read "Light sleet in the morning. 10 mm of freezing rain expected." The
        # freezing rain at night is unlikely.
        pytest.param(
            [
                (0, 6, _ice("sleet", 0.5, 0.9)),
                (18, 24, _ice("ice", 1.5, 0.1)),
            ],
            [
                ["during", "light-sleet", "morning"],
                ["of-expected", ["millimeters", 12], "medium-sleet"],
            ],
            id="amount-of-the-ice-it-names",
        ),
        # One breezy hour hid the fog of its whole part of the day
        pytest.param(
            [(0, 6, DENSE_FOG), (3, 4, {"windSpeed": 7.0})],
            [["during", "fog", "morning"]],
            id="breezy-hour-in-the-fog",
        ),
        # Two violent hours made a breezy day "very windy throughout the day"
        pytest.param(
            [(0, 24, {"windSpeed": 7.0}), (6, 12, {"windSpeed": 20.0})],
            [
                ["for-day", ["and", "light-clouds", "light-wind"]],
                ["during", "heavy-wind", "afternoon"],
            ],
            id="very-windy-in-one-part",
        ),
        # Readers preferred "very windy throughout" from two parts of a windy day on, and
        # to hear of the wind once when it is only one part
        pytest.param(
            [
                (0, 24, {"windSpeed": 12.0}),
                (0, 3, LIGHT_RAIN),
                (12, 24, {"windGust": 30.0}),
            ],
            [
                ["for-day", ["and", "light-clouds", "heavy-wind"]],
                ["during", "light-rain", "morning"],
            ],
            id="windy-day-with-a-very-windy-evening-and-night",
        ),
        pytest.param(
            [
                (0, 24, {"windSpeed": 12.0}),
                (0, 3, LIGHT_RAIN),
                (12, 15, {"windGust": 30.0}),
            ],
            [
                ["during", "light-rain", "morning"],
                ["during", "heavy-wind", "evening"],
            ],
            id="windy-day-with-a-very-windy-evening",
        ),
        # A real day of six hours at 10-12 m/s lost its wind to an hour of dense fog
        pytest.param(
            [
                (0, 12, {"windSpeed": 11.0}),
                (0, 5, LIGHT_RAIN),
                (20, 21, DENSE_FOG),
            ],
            [
                ["during", "light-rain", "morning"],
                ["until", "medium-wind", "evening"],
                ["during", "fog", "night"],
            ],
            id="hour-of-fog-in-a-windy-day",
        ),
        # Read "Foggy in the morning and evening"
        pytest.param(
            [
                (0, 6, {"visibility": 2500, "smoke": 60.0, "dewPoint": 5.0}),
                (12, 18, DENSE_FOG),
            ],
            [["during", "smoke", "morning"], ["during", "fog", "evening"]],
            id="smoke-and-fog-apart",
        ),
        # Fog lasts three of these hours; the rest of the part of the day is only hazy
        pytest.param(
            [
                (0, 3, DENSE_FOG),
                (3, 12, {"visibility": 2500, "dewPoint": 5.0}),
            ],
            [["during", "fog", "morning"], ["during", "haze", "afternoon"]],
            id="fog-and-haze-apart",
        ),
    ],
)
def test_what_a_day_says(changes, expected):
    """Real days whose summary hid something or said it of the wrong part of the day.
    ``changes`` are (first hour from 06:00, end, values)."""
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for start, end, values in changes:
        for hour in hours[start:end]:
            hour.update(values)

    _, text = calculate_day_text(hours, True, "UTC", "day")

    assert _sentences(text) == expected


@pytest.mark.parametrize(
    ("first", "then", "expected"),
    [
        # Had no words at all
        pytest.param(
            ("none", 1.0), ("snow", 0.5), "light-precipitation", id="unknown-type"
        ),
        # Heavy freezing rain later in the hour made the sleet before it heavy
        pytest.param(("sleet", 0.5), ("ice", 20.0), "light-sleet", id="own-strength"),
    ],
)
def test_the_next_hour_describes_the_type_that_starts_first(first, then, expected):
    """The words of the next hour are those of its first type, with its own strength."""
    minutes = [
        {
            "precipType": precip_type,
            "precipIntensity": rate,
            "snowIntensity": rate * 10,
        }
        for precip_type, rate in [first] * 20 + [then] * 41
    ]

    text, _ = calculate_minutely_text(minutes, "cloudy", "darksky")

    assert text == ["for-hour", expected]


def _dry(text):
    """A dry day of a week whose summary says ``text``."""
    return {"icon": "wind", "summaryText": ["for-day", text]}


def _wet(precip_type, text, amount, rate, wind=None):
    """A day of a week with ``amount`` mm of precipitation at up to ``rate`` mm/h, and
    ``wind`` all day."""
    summary = ["during", text, "evening"]
    if wind:
        summary = ["multiple-sentences", ["for-day", wind], summary]
    key = "snowAccumulation" if precip_type == "snow" else "liquidAccumulation"
    return {
        "precipType": precip_type,
        "precipProbability": 0.9,
        key: amount,
        f"{precip_type}IntensityMax": rate,
        "icon": precip_type,
        "summaryText": summary,
    }


@pytest.mark.parametrize(
    ("days", "expected", "expected_icon"),
    [
        # A day of "thunderstorms and heavy snow" is a day of heavy snow
        pytest.param(
            {
                3: _wet("snow", ["and", "thunderstorm", "heavy-snow"], 90, 50.0)
                | {"icon": "thunderstorm"}
            },
            [["during", ["and", "thunderstorm", "heavy-snow"], "monday"]],
            "thunderstorm",
            id="heavy-snow-beside-a-storm",
        ),
        # Had the icon of one windy day that the text doesn't mention
        pytest.param(
            {3: _dry("medium-wind")},
            [["for-week", "no-precipitation"]],
            "clear-day",
            id="icon-of-something-it-says",
        ),
        # 0.3 mm of drizzle turned "Breezy today through Thursday" into "Drizzle today"
        pytest.param(
            {
                **dict.fromkeys(range(7), _dry("light-wind")),
                0: _wet("rain", "very-light-rain", 0.3, 0.2, wind="light-wind"),
            },
            [
                ["during", "very-light-rain", "today"],
                ["during", "light-wind", ["through", "today", "thursday"]],
            ],
            "wind",
            id="trace-of-drizzle-in-a-breezy-week",
        ),
        # Gave way to "Very windy on Sunday"
        pytest.param(
            {
                **dict.fromkeys(range(8), _dry("medium-wind")),
                2: _dry("heavy-wind"),
                4: _wet("rain", "medium-rain", 20, 5.0, wind="medium-wind"),
            },
            [
                ["for-week", "medium-wind"],
                ["during", "heavy-wind", "sunday"],
                ["during", "medium-rain", "tuesday"],
            ],
            "wind",
            id="one-very-windy-day-in-a-windy-week",
        ),
        # Two windy days made the whole breezy week windy
        pytest.param(
            {
                **dict.fromkeys(range(8), _dry("light-wind")),
                4: _dry("medium-wind"),
                5: _dry("medium-wind"),
            },
            [
                ["for-week", "light-wind"],
                ["during", "medium-wind", ["and", "tuesday", "wednesday"]],
            ],
            "wind",
            id="windy-on-its-days",
        ),
        # Read "Mixed precipitation" on all three days
        pytest.param(
            {
                1: _wet("rain", "light-rain", 5, 1.0),
                2: _wet("rain", "light-rain", 5, 1.0),
                4: _wet("snow", "very-light-snow", 20, 1.0),
            },
            [
                ["over-weekend", "light-rain"],
                ["during", "very-light-snow", "tuesday"],
            ],
            "rain",
            id="rain-and-snow-apart",
        ),
        # Rain, snow, fog and wind on other days made four sentences
        pytest.param(
            {
                0: _wet("rain", "medium-rain", 20, 5.0),
                2: _wet("snow", "medium-snow", 90, 20.0),
                4: _dry("fog"),
                6: _dry("heavy-wind"),
            },
            [
                ["during", "medium-rain", "today"],
                ["during", "medium-snow", "sunday"],
                [
                    "and",
                    ["during", "fog", "tuesday"],
                    ["during", "heavy-wind", "thursday"],
                ],
            ],
            "wind",
            id="at-most-three-sentences",
        ),
        # Read "Light rain on Monday", with a rain icon
        pytest.param(
            {
                3: _wet("rain", ["and", "light-rain", "medium-freezing-rain"], 5, 1.0),
            },
            [["during", ["and", "light-rain", "medium-freezing-rain"], "monday"]],
            "sleet",
            id="freezing-rain-beside-rain",
        ),
        # Five severe things on five days
        pytest.param(
            {
                0: _wet("rain", "medium-rain", 20, 5.0),
                2: _wet("snow", ["and", "medium-snow", "medium-freezing-rain"], 90, 20),
                3: _wet("snow", "medium-snow", 90, 20.0),
                4: _dry("fog"),
                6: _dry("heavy-wind"),
            },
            [
                [
                    "and",
                    ["during", "medium-rain", "today"],
                    ["during", "medium-snow", ["and", "sunday", "monday"]],
                ],
                ["during", "medium-freezing-rain", "sunday"],
                [
                    "and",
                    ["during", "fog", "tuesday"],
                    ["during", "heavy-wind", "thursday"],
                ],
            ],
            "sleet",
            id="five-things-in-three-sentences",
        ),
        # Read "Rain on Monday", as only the first type of a day carries its "possible"
        pytest.param(
            {
                3: _wet("rain", ["and", "possible-light-snow", "medium-rain"], 1.2, 1.2)
                | {"icon": "clear-day"},
            },
            [["during", "possible-light-rain", "monday"]],
            "clear-day",
            id="two-types-that-are-only-possible",
        ),
        # The peak rate of the midnight totals made "Rain" of it
        pytest.param(
            {
                2: _wet("rain", "light-rain", 5, 1.0) | {"rainIntensityMax": 9.0},
                4: _wet("rain", "light-rain", 5, 1.0),
            },
            [["during", "light-rain", ["and", "sunday", "tuesday"]]],
            "rain",
            id="as-wet-as-its-days",
        ),
    ],
)
def test_what_a_week_says(days, expected, expected_icon):
    """Real weeks that said one thing and hid the rest, or said it of the wrong days.
    ``days`` maps the index of a day, today being a Friday, to its values."""
    week = _dry_week({})
    for index, values in days.items():
        week[index].update(values)

    text, icon = calculate_weekly_text(week, "UTC")

    assert _sentences(text) == expected
    assert icon == expected_icon


def test_a_week_names_only_its_own_days():
    """Asked on a Monday "tomorrow" and "sunday" are five days apart, not a weekend, and
    five windy days of a requested range aren't "throughout the week"."""
    week = _dry_week({1: BREEZY, 6: BREEZY})
    for day in week:
        day["time"] += 3 * 86400
    windy_range = _dry_week(dict.fromkeys(range(5), WINDY))[:5]

    text, _ = calculate_weekly_text(week, "UTC")
    range_text, _ = calculate_weekly_text(windy_range, "UTC", relative_day_names=False)

    assert text[1] == ["during", "light-wind", ["and", "tomorrow", "sunday"]]
    assert range_text == ["during", "medium-wind", ["through", "friday", "tuesday"]]
