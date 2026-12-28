"""Thunderstorm wording in currently/hourly, daily, 24-hour and weekly summaries.

Thunderstorms are decided by the multi-index score in
``PirateTextHelper.calculate_thunderstorm_text`` (CAPE, lifted index, K index and
vertical velocity, damped by CIN, dewpoint depression and PoP). These tests pin the
user-visible outcome of that score in each summary type.
"""

import pytest

from API.constants.shared_const import MISSING_DATA
from API.PirateDailyText import calculate_day_text
from API.PirateText import calculate_text
from API.PirateWeeklyText import calculate_weekly_text
from tests.helpers.text import BASE_TIME, HOUR, make_hour, make_hours

# 5 mm/h rain with 80% PoP: a clearly wet hour whose storm wording depends on
# the stability indices alone.
RAIN = {
    "precipType": "rain",
    "rainIntensity": 5.0,
    "liquidAccumulation": 5.0,
    "precipProbability": 0.8,
    "cloudCover": 0.8,
}

# Moderate CAPE plus unstable lifted index, high K index and ascent. CAPE alone
# (1500 J/kg) only reaches "possible"; the other indices push it to a storm.
UNSTABLE = {
    "cape": 1500,
    "liftedIndex": -5.0,
    "kIndex": 35.0,
    "verticalVelocity": -0.5,
}


@pytest.mark.parametrize(
    ("overrides", "summary_type", "icon_set", "expected"),
    [
        pytest.param(
            {"cape": 2600},
            "hour",
            "darksky",
            ("thunderstorm", "thunderstorm"),
            id="high-cape-storm",
        ),
        pytest.param(
            {**UNSTABLE, "convectiveInhibition": -30.0},
            "hour",
            "darksky",
            ("thunderstorm", "thunderstorm"),
            id="multi-index-storm-weak-cin",
        ),
        pytest.param(
            {**UNSTABLE, "convectiveInhibition": -200.0},
            "hour",
            "darksky",
            ("medium-rain", "rain"),
            id="strong-cin-cap-suppresses",
        ),
        pytest.param(
            {"cape": 2600, "precipProbability": 0.2},
            "hour",
            "darksky",
            ("possible-medium-rain", "partly-cloudy-day"),
            id="low-pop-suppresses",
        ),
        pytest.param(
            {"cape": 1500},
            "current",
            "darksky",
            ("medium-rain", "rain"),
            id="currently-drops-possible-storm",
        ),
        pytest.param(
            {"cape": 1500},
            "hour",
            "pirate",
            (["accompanied-by", "medium-rain", "possible-thunderstorm"], "rain"),
            id="hourly-possible-storm-beside-the-rain",
        ),
    ],
)
def test_hourly_thunderstorm_text(overrides, summary_type, icon_set, expected):
    """Pin when an hour's rain text becomes a thunderstorm.

    Guards the score thresholds and suppressors (a strong CIN cap or PoP below
    PRECIP_PROB_THRESHOLD must veto even high CAPE), and the rule that
    currently never shows a merely "possible" storm.
    """
    hour = make_hour(**{**RAIN, **overrides})

    assert (
        calculate_text(hour, isDayTime=True, type=summary_type, icon=icon_set)
        == expected
    )


def test_daily_thunderstorms_joined_with_precipitation():
    """When storms cover every rainy period, the storm text replaces the rain
    text instead of listing both. The 40 mm of rain is still given in its own
    sentence.
    """
    hours = make_hours(8, **RAIN, cape=2600)

    icon, summary = calculate_day_text(
        hours=hours, is_day_time=True, time_zone="UTC", mode="daily"
    )

    assert summary == [
        "multiple-sentences",
        ["sentence", ["for-day", "thunderstorm"]],
        [
            "sentence",
            ["of-expected", ["millimeters", 40], "medium-rain"],
        ],
    ]
    assert icon == "thunderstorm"


def test_daily_thunderstorms_accompany_precipitation():
    """When storms cover only some of the rainy periods, they are attached to
    the rain with "accompanied-by" ("Rain, with thunderstorms in the
    morning.") instead of a separate clause, which read awkwardly and got very
    long. All-day rain is the bare condition, and definite storms take the icon.

    00:00-05:00 UTC (the night, which runs until the 6am start of the daily
    morning) is rain with low CAPE; 06:00-09:00 UTC adds CAPE 2000.
    """
    rain = {**RAIN, "rainIntensity": 3.0, "liquidAccumulation": 3.0}
    hours = make_hours(6, **rain, cape=500) + make_hours(
        4, BASE_TIME + 6 * HOUR, **rain, cape=2000
    )

    icon, summary = calculate_day_text(
        hours=hours, is_day_time=True, time_zone="UTC", mode="daily"
    )

    assert summary == [
        "multiple-sentences",
        [
            "sentence",
            [
                "accompanied-by",
                "medium-rain",
                ["during", "thunderstorm", "morning"],
            ],
        ],
        [
            "sentence",
            ["of-expected", ["millimeters", 30], "medium-rain"],
        ],
    ]
    assert icon == "thunderstorm"


@pytest.mark.parametrize(
    ("rain", "expected"),
    [
        # A 90% chance of rain isn't only possible because its storms are
        pytest.param(
            {"precipProbability": 0.9},
            [
                "accompanied-by",
                ["during", ["and", "medium-rain", "light-wind"], "afternoon"],
                "possible-thunderstorm",
            ],
            id="likely-rain",
        ),
        # Too light to be more than possible: hedge once
        pytest.param(
            {
                "precipProbability": 0.9,
                "rainIntensity": 0.01,
                "liquidAccumulation": 0.05,
            },
            ["during", ["and", "possible-thunderstorm", "light-wind"], "afternoon"],
            id="possible-rain",
        ),
    ],
)
def test_possible_storms_do_not_replace_likely_rain(rain, expected):
    """Possible storms in the same periods as the rain replaced it, so a day with
    a 96% chance of rain only read "Possible thunderstorms in the afternoon".
    """
    hours = make_hours(24, BASE_TIME + 6 * HOUR)
    for hour in hours[6:12]:
        hour.update({**RAIN, "liquidAccumulation": 1.0, "windSpeed": 8.0, "cape": 1500})
        hour.update(rain)

    _, summary = calculate_day_text(hours, True, "UTC", "day")

    assert summary[-1] == expected


def test_daily_storms_need_an_hour_with_storms():
    """Storms are only certain when one of the hours is. The highest CAPE of one
    hour and the lowest lifted index of another used to be scored together, so a
    day read "Thunderstorms" while all its hours said "Possible Thunderstorms".
    """
    hours = make_hours(3, BASE_TIME + 6 * HOUR, **RAIN, cape=1800)
    # Each on its own scores 30-60 ("possible")
    hours[0].update(cape=2000, liftedIndex=-2.0)
    hours[1].update(liftedIndex=-6.0, kIndex=20.0, cape=1300)
    hours[2].update(cape=1300, liftedIndex=-3.0, kIndex=35.0)
    assert all(
        calculate_text(hour, True, "hour")[0][-1] == "possible-thunderstorm"
        for hour in hours
    )

    icon, summary = calculate_day_text(hours, True, "UTC", "daily")

    assert "possible-thunderstorm" in str(summary)
    assert icon == "rain"


def test_daily_storms_keep_their_rain_period():
    """A single spell of rain that only clips the morning drops the morning
    from its time phrase, but not when the storms it is accompanied by are in
    the morning: "rain from afternoon until night, with thunderstorms in the
    morning" would put the storms where the summary says there is no rain.

    Rain from 11:00 to 01:00 UTC with a storm at 11:00.
    """
    rain = {**RAIN, "rainIntensity": 1.0, "liquidAccumulation": 1.0}
    hours = make_hours(24, BASE_TIME + 6 * HOUR, cloudCover=0.95)
    for hour in hours[5:20]:
        hour.update(rain)
    hours[5].update(cape=3000, liftedIndex=-6.0, kIndex=38.0)

    _, summary = calculate_day_text(
        hours=hours, is_day_time=True, time_zone="UTC", mode="daily"
    )

    assert summary[1] == [
        "sentence",
        [
            "accompanied-by",
            ["until", "light-rain", "night"],
            ["during", "thunderstorm", "morning"],
        ],
    ]


def test_24hour_thunderstorms_starting_later():
    """The 24-hour ("hour" mode) summary must name the later period where storms
    occur rather than describing the whole window.

    Starts dry at 03:00 UTC; storms from 06:00 UTC.
    """
    start = BASE_TIME + 3 * HOUR
    hours = make_hours(3, start) + make_hours(4, start + 3 * HOUR, **RAIN, cape=2600)

    icon, summary = calculate_day_text(
        hours=hours, is_day_time=True, time_zone="UTC", mode="hour"
    )

    assert summary == [
        "multiple-sentences",
        ["sentence", ["during", "thunderstorm", "today-morning"]],
        [
            "sentence",
            ["of-expected", ["millimeters", 20], "medium-rain"],
        ],
    ]
    assert icon == "thunderstorm"


def test_weekly_thunderstorms():
    """Weekly text must put storms in front of the rain for the days that have
    them, and use the storm icon when most rainy days are stormy.
    """
    week = [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "partly-cloudy-day",
            "precipType": "none",
            "liquidAccumulation": 0.0,
            "rainIntensityMax": 0.0,
            "precipProbability": 0.0,
            "temperatureHigh": 24.0,
            "cape": MISSING_DATA,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
        }
        for day in range(8)
    ]
    for day, cape in ((0, 2000), (1, 2500)):
        week[day].update(
            icon="thunderstorm",
            precipType="rain",
            liquidAccumulation=10.0,
            rainIntensityMax=5.0,
            precipProbability=0.8,
            cape=cape,
        )

    text, icon = calculate_weekly_text(weekArr=week, timeZone="UTC", icon="darksky")

    # text[2] is the week's temperature trend, which is not under test here.
    assert text[:2] == [
        "with",
        [
            "during",
            ["and", "thunderstorm", "medium-rain"],
            ["and", "today", "tomorrow"],
        ],
    ]
    assert icon == "thunderstorm"


@pytest.mark.parametrize(
    ("storm_days", "expected", "expected_icon"),
    [
        pytest.param(8, ["and", "thunderstorm", "medium-rain"], "thunderstorm"),
        pytest.param(4, ["and", "thunderstorm", "medium-rain"], "thunderstorm"),
        pytest.param(3, ["and", "medium-rain", "possible-thunderstorm"], "rain"),
        pytest.param(0, "medium-rain", "rain"),
    ],
)
def test_rain_every_day_of_the_week_keeps_its_thunderstorms(
    storm_days, expected, expected_icon
):
    """A week with rain on all eight days read "Rain throughout the week" however
    many of them had thunderstorms: only two to seven days were checked for them.
    A windy day's icon is the wind's, so the days' summaries are what count.
    """
    week = [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "wind",
            "precipType": "rain",
            "precipProbability": 0.8,
            "liquidAccumulation": 10.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "rainIntensityMax": 5.0,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "temperatureHigh": 24.0,
            "summaryText": [
                "for-day",
                "thunderstorm" if day < storm_days else "medium-rain",
            ],
        }
        for day in range(8)
    ]

    text, icon = calculate_weekly_text(week, "UTC")

    assert text[1] == ["for-week", expected]
    assert icon == expected_icon


def test_week_with_storms_but_no_precipitation_words_is_unavailable():
    """A day whose text generation failed can leave a storm icon and no totals. The
    missing words must not be joined to the storms: they can't be translated.
    """
    week = [
        {
            "time": BASE_TIME + day * 86400,
            "icon": "thunderstorm" if day == 2 else "clear-day",
            "precipType": "none",
            "precipProbability": 0.0,
            "liquidAccumulation": 0.0,
            "snowAccumulation": 0.0,
            "iceAccumulation": 0.0,
            "rainIntensityMax": 0.0,
            "snowIntensityMax": 0.0,
            "iceIntensityMax": 0.0,
            "temperatureHigh": 24.0,
            "summaryText": None if day == 2 else ["for-day", "clear"],
        }
        for day in range(8)
    ]

    assert calculate_weekly_text(week, "UTC")[0][1] == ["for-week", "unavailable"]


def test_daily_storm_ignores_cape_from_low_pop_hours():
    """Daily storm strength must use only CAPE from hours with PoP >=
    PRECIP_PROB_THRESHOLD.

    Low-PoP rain hours carry CAPE 3000 and likely-rain hours carry CAPE 1500
    (a "possible" storm on its own). If the PoP guard in the daily aggregation is
    dropped, the 3000 J/kg leaks in and the day is upgraded to a full
    thunderstorm.
    """
    low_pop = {**RAIN, "precipProbability": 0.1, "cape": 3000}
    likely = {**RAIN, "cape": 1500}
    hours = [
        make_hour(BASE_TIME + i * HOUR, **(low_pop if i % 2 == 0 else likely))
        for i in range(8)
    ]

    icon, summary = calculate_day_text(
        hours=hours, is_day_time=True, time_zone="UTC", mode="daily"
    )

    assert summary == [
        "multiple-sentences",
        [
            "sentence",
            [
                "accompanied-by",
                ["for-day", ["intermittent", "medium-rain"]],
                "possible-thunderstorm",
            ],
        ],
        [
            "sentence",
            ["of-expected", ["millimeters", 40], "medium-rain"],
        ],
    ]
    assert icon == "rain"
