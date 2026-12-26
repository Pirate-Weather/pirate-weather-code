# %% Script to contain the functions that can be used to generate the text summary of the forecast data for Pirate Weather
import math

from API.constants.shared_const import MISSING_DATA
from API.constants.text_const import DEFAULT_POP, DEFAULT_VISIBILITY
from API.PirateConditions import (
    SKY_TEXTS,
    icon_of,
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

    Precipitation comes first, a thunderstorm in its place or the wind beside it,
    then wind, then fog, then the sky.
    The icon follows the same order, but precipitation that is only possible has no
    Dark Sky icon and leaves it to the next condition.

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
    precip_text, precip_icon = calculate_precip_text(
        hourObject["precipType"],
        type,
        hourObject.get("liquidAccumulation", 0.0),
        hourObject.get("snowAccumulation", 0.0),
        hourObject.get("iceAccumulation", 0.0),
        pop,
        icon,
        isDayTime,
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
        precip_icon = None
    if has_lightning:
        storm_text = "thunderstorm"
        precip_text = None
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

    fog_text = visibility_text(
        visibility,
        temperature,
        dew_point,
        wind_speed,
        hourObject.get("smoke", MISSING_DATA),
    )
    windy_text = wind_text(wind_speed)
    sky_text = SKY_TEXTS[sky_level(cloud_cover)]

    # Current conditions leave out a thunderstorm that is only possible
    says_storm = storm_text == "thunderstorm" or (storm_text and not is_current)

    # The most serious things found: precipitation with a thunderstorm in its place or the
    # wind beside it, then wind, then fog, then the sky
    if says_storm:
        c_text = storm_text
    elif precip_text and windy_text:
        c_text = ["and", precip_text, windy_text]
    elif windy_text and sky_text != "clear":
        c_text = ["and", windy_text, sky_text]
    else:
        c_text = precip_text or windy_text or fog_text or sky_text

    # The icon of the first of them that has one. Precipitation that is only possible has
    # none in the Dark Sky set and leaves it to the next.
    c_icon = None
    if storm_text and (precip_icon or not precip_text):
        c_icon = icon_of(storm_text, icon, isDayTime)
    if c_icon is None and precip_text:
        c_icon = precip_icon
    if c_icon is None:
        c_icon = icon_of(windy_text or fog_text or sky_text, icon, isDayTime)
    return c_text, c_icon
