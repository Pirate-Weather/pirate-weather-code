# %% Script to contain the functions that can be used to generate the weekly text summary of the forecast data for Pirate Weather

import datetime
import math
from itertools import groupby, pairwise, takewhile
from typing import NamedTuple

import numpy as np

from API.constants.api_const import PRECIP_TYPES
from API.constants.text_const import (
    DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    DEFAULT_POP,
    FORECAST_DAYS,
    MILDER_CONDITION_MIN_SHARE,
    PRECIP_INTENSITY_THRESHOLDS,
    PRECIP_PROB_THRESHOLD,
    SNOW_INTENSITY_THRESHOLDS,
    SNOW_TO_LIQUID_RATIO,
    STEADY_TEMPERATURE_RANGE_C,
    WEEK_CONDITION_MIN_DAYS,
    WEEK_MAX_SENTENCES,
    WEEK_MIXED_PRECIP_MIN_TYPES,
    WEEK_THUNDERSTORM_MIN_SHARE,
)
from API.PirateConditions import (
    BACKGROUND,
    ICY_TEXTS,
    MILD,
    PRECIP_TEXTS,
    SERIOUSNESS,
    SEVERE,
    SKY_TEXTS,
    VISIBILITY_TEXTS,
    WIND_TEXTS,
    Condition,
    choose_sentences,
    icon_of,
    is_severe,
    join_sentences,
    join_with_and,
    leaves,
    most_serious_icon,
)
from API.PirateDailyText import get_zone
from API.PirateTextHelper import calculate_precip_text, most_common

# Texts that state precipitation, strongest first, and the ones that are only possible
PRECIPITATION_TEXTS = (
    *(
        PRECIP_TEXTS[PRECIP_TYPES[kind]][strength]
        for strength in (3, 2, 1, 0)
        for kind in ("none", "rain", "snow", "sleet", "ice")
    ),
    "mixed-precipitation",
    "thunderstorm",
)
POSSIBLE_PRECIPITATION_TEXTS = {f"possible-{text}" for text in PRECIPITATION_TEXTS}
# Icons that mean precipitation is expected (not just "possible-..."), in either set
PRECIPITATION_ICONS = {
    icon_of(text, icon_set)
    for text in PRECIPITATION_TEXTS
    for icon_set in ("darksky", "pirate")
}
SKY_ICONS = {
    icon_of(text, icon_set, is_day)
    for text in SKY_TEXTS
    for icon_set in ("darksky", "pirate")
    for is_day in (True, False)
}
# The precipitation type of a text that states it
PRECIP_TYPE_OF = {
    text: precip_type for precip_type, texts in PRECIP_TEXTS.items() for text in texts
}


class _Measure(NamedTuple):
    """What the precipitation of a day is judged by, for one type."""

    # The keys of its accumulation (mm) and peak intensity (mm/h) in a day
    amount_key: str
    rate_key: str
    # The accumulation (mm) that counts
    min_amount: float
    # The intensity (mm/h) assumed when no day has one: plain "rain" or "snow"
    assumed_rate: float


RAIN = _Measure(
    amount_key="liquidAccumulation",
    rate_key="rainIntensityMax",
    min_amount=DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    assumed_rate=PRECIP_INTENSITY_THRESHOLDS["mid"],
)
SNOW = _Measure(
    amount_key="snowAccumulation",
    rate_key="snowIntensityMax",
    min_amount=DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM,
    assumed_rate=SNOW_INTENSITY_THRESHOLDS["mid"],
)
ICE = _Measure(
    amount_key="iceAccumulation",
    rate_key="iceIntensityMax",
    min_amount=DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM,
    assumed_rate=PRECIP_INTENSITY_THRESHOLDS["mid"],
)
MEASURES = {
    PRECIP_TYPES["rain"]: RAIN,
    PRECIP_TYPES["snow"]: SNOW,
    PRECIP_TYPES["sleet"]: ICE,
    PRECIP_TYPES["ice"]: ICE,
}


class _WeekDay(NamedTuple):
    """What the week needs of one of its days, read once (see _read_day)."""

    index: int
    name: str
    # The day itself, in SI units, and its precipitation type and chance (0 to 1)
    numbers: dict
    precip_type: str
    pop: float
    # Every text of its own summary, empty when that failed
    texts: set
    # The strongest fog, smoke, mist or haze and the strongest wind of the summary, or None
    visibility_text: str | None
    wind_text: str | None
    # The main precipitation the summary states, and the sleet or freezing rain beside it,
    # or None
    main_text: str | None
    icy_text: str | None
    has_storms: bool
    # Whether it is likely to reach the daily accumulation that counts
    reaches_limit: bool
    # Whether the week names its precipitation, and as more than possible
    is_wet: bool
    is_certain: bool
    # Whether that is too little to hide other conditions of the week
    is_trace: bool


def _read_day(index, name, day):
    """The _WeekDay of a day: its numbers and what its own summary says."""
    # A missing chance of precipitation is taken as certain
    pop = day["precipProbability"]
    if math.isnan(pop):
        pop = DEFAULT_POP
    measure = MEASURES.get(day["precipType"])
    reaches_limit = (
        measure is not None
        and pop >= PRECIP_PROB_THRESHOLD
        and day[measure.amount_key] >= measure.min_amount
    )

    said = list(leaves(day.get("summaryText")))
    texts = set(said)
    hedged = texts & POSSIBLE_PRECIPITATION_TEXTS
    # "Possible flurries and rain" states nothing, though its second type isn't hedged;
    # "light rain, with possible thunderstorms" states the rain
    is_only_possible = not hedged <= {"possible-thunderstorm"}
    stated = [
        text
        for text in said
        if text in PRECIPITATION_TEXTS
        and (text == "thunderstorm" or not is_only_possible)
    ]
    main_text, icy_text = _precipitation_stated(said, stated)
    visibility_text = _strongest_said(texts, VISIBILITY_TEXTS)
    wind_text = _strongest_said(texts, WIND_TEXTS)

    # The day's own summary decides, so the week doesn't name a day whose summary is dry
    # or leave out one that states precipitation. Its 6am-6am window puts rain before 6am
    # on the day before, unlike the midnight totals, and its icon can be the wind's or the
    # fog's. A day that only says "possible" also has to reach the daily accumulation.
    if texts:
        is_certain = bool(stated)
        is_wet = is_certain or (reaches_limit and bool(hedged))
    else:  # The day's text generation failed
        is_certain = True
        is_wet = day["icon"] in PRECIPITATION_ICONS or reaches_limit

    return _WeekDay(
        index=index,
        name=name,
        numbers=day,
        precip_type=day["precipType"],
        pop=pop,
        texts=texts,
        visibility_text=visibility_text,
        wind_text=wind_text,
        main_text=main_text,
        icy_text=icy_text,
        has_storms="thunderstorm" in texts or day["icon"] == "thunderstorm",
        reaches_limit=reaches_limit,
        is_wet=is_wet,
        is_certain=is_certain,
        is_trace=not reaches_limit
        and _is_trace(
            day,
            stated,
            has_other=bool(visibility_text or wind_text),
        ),
    )


def _precipitation_stated(said, stated):
    """
    The main precipitation a day's summary states and the sleet or freezing rain beside
    it, or None. The main type comes first; the expected amount after it ("1-3 cm of
    snow") names a type without its intensity.

    Parameters:
    - said (list): The texts of the summary, in order.
    - stated (list): Those that state precipitation.
    """
    before_amount = takewhile(lambda text: text != "of-expected", said)
    texts = [text for text in before_amount if text in stated]
    # "Thunderstorms and heavy snow" is a day of heavy snow
    beside_storm = [text for text in texts if text != "thunderstorm"]
    main_text = (beside_storm or texts or [None])[0]
    icy_text = next((text for text in beside_storm[1:] if text in ICY_TEXTS), None)
    return main_text, icy_text


def _is_trace(day, stated, has_other):
    """Whether a day that stays under its own type's accumulation has only a trace of
    precipitation beside its wind or fog (``has_other``): at most light rain or snow in
    its summary (``stated``)."""
    only_precipitation = not has_other and (
        bool(stated) or day["icon"] in PRECIPITATION_ICONS
    )
    liquid = (
        day["liquidAccumulation"]
        + day["snowAccumulation"] / SNOW_TO_LIQUID_RATIO
        + day["iceAccumulation"]
    )
    is_mixed = day["precipType"] == PRECIP_TYPES["mixed"]
    return not (
        only_precipitation
        or (is_mixed and liquid >= DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM)
        or any(SERIOUSNESS[text] == SEVERE for text in stated)
    )


def _strongest_said(texts, mild_to_severe):
    """The last of the texts from mild to severe that a day's summary says, or None."""
    return next((text for text in reversed(mild_to_severe) if text in texts), None)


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


def _wind_and_fog(week, icon):
    """
    What the week could say of fog, smoke, mist or haze, and of the wind: what at least
    WEEK_CONDITION_MIN_DAYS have, or one day when it is severe. Read from each day's
    summary rather than its icon, which in the Dark Sky set is "fog" for mist, haze and
    smoke as well.
    """
    visibility = {day.index: day.visibility_text for day in week if day.visibility_text}
    wind = {day.index: day.wind_text for day in week if day.wind_text}

    conditions = []
    for text_by_day, mild_to_severe in (
        (visibility, VISIBILITY_TEXTS),
        (wind, WIND_TEXTS),
    ):
        if not text_by_day:
            continue
        # The strongest text, only on its days
        strongest = max(text_by_day.values(), key=mild_to_severe.index)
        days = _days_with(strongest, text_by_day)
        is_said = (
            len(days) >= WEEK_CONDITION_MIN_DAYS or SERIOUSNESS[strongest] == SEVERE
        )

        # The next one, when it covers clearly more days: "Windy throughout the week. Very
        # windy on Monday." A breeze or mist is only background to what is said.
        milder_texts = [
            text for index, text in text_by_day.items() if index not in days
        ]
        if milder_texts:
            milder = max(milder_texts, key=mild_to_severe.index)
            milder_days = _days_with(milder, text_by_day)
            seriousness = SERIOUSNESS[milder]
            if is_said and seriousness == MILD:
                seriousness = BACKGROUND
            if len(milder_days) >= MILDER_CONDITION_MIN_SHARE * len(days):
                conditions.append(
                    Condition(milder_days, milder, seriousness, icon_of(milder, icon))
                )
        if is_said:
            conditions.append(
                Condition(
                    days, strongest, SERIOUSNESS[strongest], icon_of(strongest, icon)
                )
            )
    return conditions


def _days_with(text, text_by_day):
    """The days with a text or a more serious one. Unless it is severe, a milder day
    between them is skipped when most have it: "windy throughout the week" with one
    breezy day."""
    seriousness = SERIOUSNESS[text]
    days = [
        index
        for index, day_text in text_by_day.items()
        if SERIOUSNESS[day_text] >= seriousness
    ]
    if seriousness == SEVERE:
        return days
    days_between = [index for index in text_by_day if days[0] <= index <= days[-1]]
    return days_between if len(days) * 2 > len(days_between) else days


def _days_by_type(days):
    """The days of each precipitation type, so that rain on some days and snow on others
    are said apart, and a day of rain and freezing rain counts for both. When the days
    have three main types it is mixed precipitation on all of them."""
    by_type = {}
    main_types = set()
    for day in days:
        # The main type of the summary, which can differ from the midnight totals'
        main_type = PRECIP_TYPE_OF.get(day.main_text, day.precip_type)
        by_type.setdefault(main_type, []).append(day)
        main_types.add(main_type)
        if day.icy_text:
            by_type.setdefault(PRECIP_TYPE_OF[day.icy_text], []).append(day)
    # Days without a known type go with the first other one; they can be included because
    # their daily icon shows precipitation
    unknown = by_type.pop(PRECIP_TYPES["none"], [])
    if unknown:
        first_type = next(iter(by_type), PRECIP_TYPES["none"])
        known = by_type.get(first_type, [])
        by_type[first_type] = [day for day in days if day in (*known, *unknown)]
    main_types.discard(PRECIP_TYPES["none"])
    # Rain, snow and an hour of freezing rain beside one of them still are three sentences
    if (
        len(main_types) >= WEEK_MIXED_PRECIP_MIN_TYPES
        or len(by_type) > WEEK_MAX_SENTENCES
    ):
        return {PRECIP_TYPES["mixed"]: days}
    return by_type


def _is_beside(day, precip_type):
    """Whether a type is the sleet or freezing rain beside the main one of a day."""
    return PRECIP_TYPE_OF.get(day.icy_text) == precip_type


def _week_precip_text(days, any_certain, precip_type):
    """
    The text of the week's precipitation of one type.

    Parameters:
    - days (list): The _WeekDay entries with it.
    - any_certain (bool): Whether any of it is more than possible.
    - precip_type (str): The type, or "mixed".

    Returns:
    - str | None: The text, None when nothing says what falls.
    """
    # The strongest text of the days' own summaries. The midnight totals can hold a rate
    # of another day's night or of an hour that is only possible. A day without a summary,
    # or one that only says "thunderstorms", gives no strength.
    texts = [
        day.icy_text if _is_beside(day, precip_type) else day.main_text for day in days
    ]
    stated = [text for text in texts if text]
    strongest_stated = min(stated, key=PRECIPITATION_TEXTS.index, default=None)
    all_say_it = "thunderstorm" not in stated and all(day.texts for day in days)
    if strongest_stated and all_say_it and precip_type != PRECIP_TYPES["mixed"]:
        return strongest_stated

    # Otherwise the totals. Only the type's own amount counts, or a trace of the others
    # would make it mixed again.
    amounts = []
    peak_rates = []
    own_measure = MEASURES.get(precip_type)
    for measure in (RAIN, SNOW, ICE):
        counts = own_measure in (measure, None)
        amount = sum(day.numbers[measure.amount_key] for day in days)
        amounts.append(amount if counts else 0.0)
        rates = [day.numbers.get(measure.rate_key, 0) for day in days]
        known_rates = [rate for rate in rates if not math.isnan(rate)]
        peak_rates.append(max(known_rates, default=measure.assumed_rate))
    rain_rate, snow_rate, ice_rate = peak_rates
    text = calculate_precip_text(
        precip_type,
        "week",
        *amounts,
        # Only possible on every day, so only possible for the week
        max(day.pop for day in days) if any_certain else 0,
        eff_rain_intensity=rain_rate,
        eff_snow_intensity=snow_rate,
        eff_ice_intensity=ice_rate,
    )
    # Precipitation before 6am is in the day before's summary but not in its midnight
    # totals, and a day can miss the rate of the week's type: take the summaries' text then
    misses_rate = own_measure is not None and any(
        math.isnan(day.numbers.get(own_measure.rate_key, 0)) for day in days
    )
    if strongest_stated and (text is None or misses_rate):
        return strongest_stated
    return text


def _precipitation(week, icon):
    """The Conditions of the week's precipitation with its thunderstorms, one for each
    type, or None when nothing says what falls."""
    # If no summary mentions precipitation the totals decide alone, but only as possible
    # precipitation
    wet_days = [day for day in week if day.is_wet]
    if not wet_days:
        wet_days = [day for day in week if day.reaches_limit]
    if not wet_days:
        return []

    conditions = []
    for precip_type, days in _days_by_type(wet_days).items():
        text = _week_precip_text(days, any(day.is_certain for day in days), precip_type)
        if text is None:
            continue
        seriousness, c_icon = SERIOUSNESS[text], icon_of(text, icon)
        # Certain thunderstorms on enough of the days lead the text and take the icon. On
        # fewer they follow it as possible thunderstorms. A storm belongs to the main type
        # of its day, or the week would name it twice.
        num_storm_days = sum(
            day.has_storms and not _is_beside(day, precip_type) for day in days
        )
        if num_storm_days and text != "thunderstorm":
            if num_storm_days >= len(days) * WEEK_THUNDERSTORM_MIN_SHARE:
                text = ["and", "thunderstorm", text]
                seriousness, c_icon = SEVERE, "thunderstorm"
            else:
                text = ["and", text, "possible-thunderstorm"]
        indices = [day.index for day in days]
        conditions.append(Condition(indices, text, seriousness, c_icon))
    return conditions or None


def _summarise_conditions(week, icon):
    """
    What the week has, without its temperatures.

    Parameters:
    - week (list): The _WeekDay entries of the week.
    - icon (str): Which icon set to use - Dark Sky or Pirate Weather

    Returns:
    - tuple: The texts of its sentences, and the icon for the week.
    """

    def say(sentence):
        text = join_with_and([condition.text for condition in sentence])
        return _on_days(text, [week[index] for index in sentence[0].periods])

    precipitation = _precipitation(week, icon)
    if precipitation is None:
        return [["for-week", "unavailable"]], _week_icon(week, [])
    fog_and_wind = _wind_and_fog(week, icon)
    # Beside more than a trace of precipitation a breeze, mist or haze is only worth a
    # sentence all week
    if precipitation and not all(day.is_trace for day in week):
        fog_and_wind = [
            condition
            for condition in fog_and_wind
            if condition.seriousness > MILD or len(condition.periods) == len(week)
        ]
    conditions = [*precipitation, *fog_and_wind]
    if not conditions:
        return [["for-week", "no-precipitation"]], _week_icon(week, [])

    # Precipitation is always said and so is everything severe. When that makes more than
    # WEEK_MAX_SENTENCES the least serious fog or wind is left out.
    sentences = choose_sentences(conditions, len(week), room=len(conditions))
    for condition in sorted(fog_and_wind, key=lambda found: found.seriousness):
        if len(sentences) <= WEEK_MAX_SENTENCES or condition.seriousness == SEVERE:
            break
        conditions.remove(condition)
        sentences = choose_sentences(conditions, len(week), room=len(conditions))
    # Up to three types of precipitation, fog and very strong wind can still make five:
    # everything milder is gone by now. Fog and wind then share one, "Foggy on Monday and
    # very windy on Friday.", and if that isn't enough the first two types do.
    fog, wind = (
        next((found for found in sentences if found[0].text == text), None)
        for text in ("fog", "heavy-wind")
    )
    wet = [sentence for sentence in sentences if sentence not in (fog, wind)]
    shared = [[sentence] for sentence in sentences]
    for pair in ((fog, wind), wet[:2]):
        if len(shared) > WEEK_MAX_SENTENCES and all(pair):
            first, second = pair
            shared.remove([first])
            shared[shared.index([second])].insert(0, first)
    texts = [join_with_and([say(sentence) for sentence in group]) for group in shared]
    # The wind leads the sentence it shares with fog
    leading = [found for found in sentences if found != fog or [fog] in shared]
    return texts, _week_icon(week, leading)


def _week_icon(week, sentences):
    """
    The icon of the most serious thing the week says that is severe or lasts at least half
    as long as the longest, so that one day of drizzle doesn't give a windy week its icon.
    Plain rain or snow gives way to anything else that is severe. If none of it has an
    icon, the usual sky of the days: an icon of wind or fog that the text leaves out only
    puzzles.
    """
    longest = max((len(sentence[0].periods) for sentence in sentences), default=0)
    counted = [
        condition
        for sentence in sentences
        if is_severe(sentence) or len(sentence[0].periods) * 2 >= longest
        for condition in sentence
    ]
    more_severe = [
        condition
        for condition in counted
        if condition.seriousness == SEVERE and not _is_plain_rain_or_snow(condition)
    ]
    icons = [day.numbers["icon"] for day in week]
    skies = [icon for icon in icons if icon in SKY_ICONS]
    return (
        most_serious_icon(more_severe)
        or most_serious_icon(counted)
        or most_common(skies or icons)
    )


def _is_plain_rain_or_snow(condition):
    """Whether a condition is rain or snow that is neither heavy nor certainly thundery."""
    texts = set(leaves(condition.text))
    plain = {"medium-rain", "medium-snow", "medium-precipitation"}
    return bool(texts & plain) and "thunderstorm" not in texts


def _temp_summary(week, unit_system):
    """
    Calculates the temperature summary of a week of FORECAST_DAYS from its highs.

    Parameters:
    - week (list): The _WeekDay entries of the week.
    - unit_system (str): Unit system for display ("us", "si", "ca", "uk")

    Returns:
    - list: A summary of the temperature for the week.
    """
    highs = [day.numbers["temperatureHigh"] for day in week]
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
        _read_day(index, name, day)
        for index, (name, day) in enumerate(zip(names, weekArr))
    ]
    texts, c_icon = _summarise_conditions(week, icon)

    # Only calculate the temperature summary if we have eight days to prevent issues with the time machine
    if len(week) == FORECAST_DAYS and not any(
        math.isnan(day["temperatureHigh"]) for day in weekArr
    ):
        texts[-1] = ["with", texts[-1], _temp_summary(week, unitSystem)]
    elif texts == [["for-week", "no-precipitation"]]:
        # Without temperatures "No precipitation." rather than "for the week"
        texts = [["no-precipitation"]]
    c_text = texts[0] if len(texts) == 1 else join_sentences(texts)

    # If we somehow have a generic precipitation icon we use rain instead. A day
    # whose text failed can have the mixed icon, which Dark Sky doesn't have.
    if c_icon == "precipitation":
        c_icon = PRECIP_TYPES["rain"]
    elif c_icon == PRECIP_TYPES["mixed"] and icon != "pirate":
        c_icon = PRECIP_TYPES["sleet"]
    return c_text, c_icon
