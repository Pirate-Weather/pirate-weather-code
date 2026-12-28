# %% Script to contain the functions that can be used to generate the text summary of the forecast data for Pirate Weather
import math

from API.constants.shared_const import MISSING_DATA
from API.constants.text_const import DEFAULT_POP, DEFAULT_VISIBILITY
from API.PirateConditions import (
    MILD,
    SERIOUSNESS,
    SEVERE,
    SKY_TEXTS,
    icon_of,
    is_covered_by_storm,
    is_too_wet_for_fog,
    join_with_and,
    sky_level,
    visibility_text,
    wind_text,
)
from API.PirateTextHelper import (
    calculate_precip_text,
    calculate_thunderstorm_text,
    fill_missing,
)


def calculate_text(
    hourObject,
    isDayTime,
    type,
    icon="darksky",
    lightning_nearby=False,
):
    """
    Calculates the textual summary and icon for an hourly forecast period.
    All inputs (hourObject) are expected in SI units:
    - Temperature in Celsius
    - Wind speed in m/s
    - Visibility in meters
    - Precipitation intensity in mm/h
    - Precipitation accumulation in mm

    Precipitation or a certain thunderstorm comes first, then fog, then wind: the two
    that matter most, and the sky without any of them. The icon shows the most
    important thing said.

    Parameters:
    - hourObject (dict): A dictionary containing hourly forecast data (in SI units).
        Expected keys: precipType, cloudCover, windSpeed, temperature. Optional:
        windGust, humidity, visibility, smoke, dewPoint, precipProbability,
        liquidAccumulation, snowAccumulation, iceAccumulation, rainIntensity,
        snowIntensity, iceIntensity, cape and the other stability indices
    - isDayTime (bool): Whether it's currently daytime
    - type (str): The type of summary being generated ("current", "hour", "hourly")
    - icon (str): Which icon set to use - "darksky" or "pirate" (default: "darksky")
    - lightning_nearby (bool): A recent satellite lightning strike is close to the
        point (current summaries only). Precipitation then reads as a thunderstorm
        whatever the stability indices say.

    Returns:
    - tuple: A tuple containing:
        - c_text (str or list): A textual summary representing the conditions for the period
        - c_icon (str): The icon representing the conditions for the period
    """
    is_current = type == "current"
    cloud_cover = hourObject["cloudCover"]
    wind_speed = hourObject["windSpeed"]
    temperature = hourObject["temperature"]
    visibility = hourObject.get("visibility", DEFAULT_VISIBILITY)
    dew_point = hourObject.get("dewPoint", MISSING_DATA)
    humidity = hourObject.get("humidity", MISSING_DATA)

    known = (temperature, wind_speed, visibility, humidity, dew_point)
    if math.isnan(cloud_cover) and all(math.isnan(value) for value in known):
        return "unavailable", "none"
    # Without a dew point the air is taken as saturated, as for the day
    dew_point = fill_missing(dew_point, temperature)

    # Current conditions describe what is happening now, at a chance of 1
    pop = (
        DEFAULT_POP if is_current else hourObject.get("precipProbability", DEFAULT_POP)
    )
    rain_rate = hourObject.get("rainIntensity", 0.0)
    snow_rate = hourObject.get("snowIntensity", 0.0)
    ice_rate = hourObject.get("iceIntensity", 0.0)
    precip_text = calculate_precip_text(
        hourObject["precipType"],
        type,
        hourObject.get("liquidAccumulation", 0.0),
        hourObject.get("snowAccumulation", 0.0),
        hourObject.get("iceAccumulation", 0.0),
        pop,
        eff_rain_intensity=rain_rate,
        eff_snow_intensity=snow_rate,
        eff_ice_intensity=ice_rate,
    )

    storm_text = None
    # Observed lightning overrides the stability score, including for
    # precipitation too light to report on its own
    has_lightning = lightning_nearby and precip_text is not None
    # Current conditions carry no "possible" hedge: at a chance of 1 it only marks
    # an intensity below the icon threshold (0.02 mm/h liquid, 0.2 mm/h snow),
    # mostly nowcast noise, reported as no precipitation
    if is_current and precip_text and precip_text.startswith("possible-"):
        precip_text = None
    if has_lightning:
        storm_text = "thunderstorm"
    elif precip_text:
        # Thunderstorms need precipitation
        storm_text = calculate_thunderstorm_text(
            hourObject.get("cape", MISSING_DATA),
            pop=pop,
            lifted_index=hourObject.get("liftedIndex"),
            cin=hourObject.get("convectiveInhibition"),
            vertical_velocity=hourObject.get("verticalVelocity"),
            k_index=hourObject.get("kIndex"),
            dewpoint=dew_point,
            temperature=temperature,
        )
        # Current conditions leave out a thunderstorm that is only possible
        if is_current and storm_text != "thunderstorm":
            storm_text = None

    fog_text = visibility_text(
        visibility,
        temperature,
        dew_point,
        wind_speed,
        hourObject.get("smoke", MISSING_DATA),
    )
    if fog_text and is_too_wet_for_fog(
        rain_rate, snow_rate, ice_rate, fill_missing(pop, DEFAULT_POP)
    ):
        fog_text = None
    windy_text = wind_text(wind_speed, hourObject.get("windGust", MISSING_DATA))
    sky_text = SKY_TEXTS[sky_level(cloud_cover)]

    return _say(
        precip_text, storm_text, fog_text, windy_text, sky_text, icon, isDayTime
    )


def _say(precip_text, storm_text, fog_text, windy_text, sky_text, icon, is_day):
    """
    Chooses what an hour says of what it has, and its icon.

    Parameters:
    - precip_text, storm_text, fog_text, windy_text (str | None): What was found.
      Without precip_text the thunderstorm is one that lightning was seen of beside a
      trace of precipitation.
    - sky_text (str): The sky.
    - icon (str): Which icon set to use
    - is_day (bool): Whether it's currently daytime

    Returns:
    - tuple: The text and the icon.
    """
    # Most hours only have their sky or their precipitation. Precipitation that is only
    # possible has no Dark Sky icon and leaves it to the sky.
    if not (storm_text or fog_text or windy_text):
        c_text = precip_text or sky_text
        c_icon = icon_of(c_text, icon, is_day)
        return c_text, c_icon or icon_of(sky_text, icon, is_day)

    # What could be said, in the order it is said
    texts = [text for text in (fog_text, windy_text) if text]
    # Beside stated precipitation a possible thunderstorm is added after "with", as for
    # the day: "possible thunderstorms" alone would hide an hour of heavy rain
    is_stated = precip_text and SERIOUSNESS[precip_text] > MILD
    storm_beside_rain = is_stated and storm_text == "possible-thunderstorm"
    main_text = storm_text or precip_text
    if storm_beside_rain:
        main_text = precip_text
    if main_text:
        # Mist, haze and smoke go without saying beside precipitation, fog doesn't
        if fog_text and SERIOUSNESS[fog_text] < SEVERE:
            texts.remove(fog_text)
        texts.insert(0, main_text)

    # An hour has room for two things and everything severe. The later one goes on a tie.
    if len(texts) > 2:
        least_serious = min(reversed(texts), key=SERIOUSNESS.get)
        if SERIOUSNESS[least_serious] < SEVERE:
            texts.remove(least_serious)

    # The icon of the most serious thing said. Precipitation that is only possible has
    # none in the Dark Sky set and leaves it to fog or wind, said or not.
    by_seriousness = sorted(texts, key=SERIOUSNESS.get, reverse=True)
    c_icon = None
    for text in (*by_seriousness, fog_text, windy_text, sky_text):
        if text and c_icon is None:
            c_icon = icon_of(text, icon, is_day)

    # A thunderstorm replaces ordinary precipitation. Heavy rain, snow and ice are said
    # beside it.
    if (
        main_text != precip_text
        and precip_text
        and not is_covered_by_storm(precip_text)
    ):
        texts[0] = ["and", storm_text, precip_text]
    # Wind on its own takes the sky's text, unless the sky is clear
    if texts == [windy_text] and sky_text != "clear":
        texts.append(sky_text)
    c_text = join_with_and(texts or [sky_text])
    if storm_beside_rain:
        c_text = ["accompanied-by", c_text, storm_text]
    return c_text, c_icon
