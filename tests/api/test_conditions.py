"""What no summary may get wrong, whatever the weather: words that can't be translated,
icons nobody draws, and severe weather that is left out."""

import pytest

from API.PirateConditions import CONDITIONS, icon_of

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

    for language, translation in loader.load_all_translations().items():
        for text in texts:
            assert translation.translate(["sentence", text]), language
    for text in CONDITIONS:
        for is_day in (True, False):
            assert icon_of(text, "darksky", is_day) in DARK_SKY_ICONS | {None}
            assert icon_of(text, "pirate", is_day) in PIRATE_ICONS | {None}
