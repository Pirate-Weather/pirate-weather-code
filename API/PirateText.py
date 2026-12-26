# %% Script to contain the functions that can be used to generate the text summary of the forecast data for Pirate Weather
import math

from API.constants.shared_const import MISSING_DATA
from API.constants.text_const import (
    DEFAULT_POP,
    DEFAULT_VISIBILITY,
)
from API.PirateTextHelper import (
    SKY_LEVELS,
    calculate_precip_text,
    calculate_sky_icon,
    calculate_thunderstorm_text,
    calculate_vis_text,
    calculate_wind_text,
    condition_icon,
    fill_missing,
    sky_level,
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
    then wind, then fog, then the sky. The icon follows the same order, but
    precipitation that is only possible has no Dark Sky icon and leaves it to the
    next condition.

    Parameters:
    - hourObject (dict): A dictionary containing hourly forecast data (in SI units).
        Expected keys: precipType, cloudCover, windSpeed, temperature. Optional:
        humidity, visibility, smoke, dewPoint, precipProbability,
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
    get = hourObject.get
    is_current = type == "current"
    cloud_cover = hourObject["cloudCover"]
    wind = hourObject["windSpeed"]
    temp = hourObject["temperature"]
    vis = get("visibility", DEFAULT_VISIBILITY)
    dew_point = get("dewPoint", MISSING_DATA)
    # Current conditions describe what is happening now, at a chance of 1
    pop = DEFAULT_POP if is_current else get("precipProbability", DEFAULT_POP)

    known = (temp, wind, vis, cloud_cover, get("humidity", MISSING_DATA), dew_point)
    if all(math.isnan(value) for value in known):
        return "unavailable", "none"
    # Without a dew point the air is taken as saturated, as for the day
    dew_point = fill_missing(dew_point, temp)

    # A missing amount counts as none, a missing intensity as what falls in the hour
    amounts = [
        fill_missing(get(key, 0.0), 0.0)
        for key in ("liquidAccumulation", "snowAccumulation", "iceAccumulation")
    ]
    rain_rate, snow_rate, ice_rate = (
        fill_missing(get(key, 0.0), amount)
        for key, amount in zip(
            ("rainIntensity", "snowIntensity", "iceIntensity"), amounts
        )
    )
    precip_text, precip_icon = calculate_precip_text(
        hourObject["precipType"],
        type,
        *amounts,
        pop,
        icon,
        isDayTime,
        eff_rain_intensity=rain_rate,
        eff_snow_intensity=snow_rate,
        eff_ice_intensity=ice_rate,
    )

    # Observed lightning overrides the stability score, including for
    # precipitation too light to report on its own
    storm_text = storm_icon = None
    has_lightning = lightning_nearby and (precip_text or precip_icon) is not None
    # Current conditions carry no "possible" hedge: at a chance of 1 it only marks
    # an intensity below the icon threshold (0.02 mm/h liquid, 0.2 mm/h snow),
    # mostly nowcast noise, reported as no precipitation
    if is_current and precip_text and precip_text.startswith("possible-"):
        precip_text = precip_icon = None
    if has_lightning:
        storm_text = storm_icon = "thunderstorm"
    elif precip_text or precip_icon:
        # Thunderstorms need precipitation
        storm_text, storm_icon = calculate_thunderstorm_text(
            get("cape", MISSING_DATA),
            pop=pop,
            icon=icon,
            is_day=isDayTime,
            lifted_index=get("liftedIndex"),
            cin=get("convectiveInhibition"),
            vertical_velocity=get("verticalVelocity"),
            k_index=get("kIndex"),
            dewpoint=dew_point,
            temperature=temp,
        )

    # What there is to say without precipitation. Without cloud cover the sky is
    # taken as clear.
    sky = sky_level(cloud_cover)
    sky_text = SKY_LEVELS[sky][0]
    wind_text = calculate_wind_text(wind)
    vis_text = calculate_vis_text(
        vis, temp, dew_point, wind, get("smoke", MISSING_DATA)
    )
    if wind_text:
        c_text = wind_text if sky == 0 else ["and", wind_text, sky_text]
        c_icon = condition_icon(wind_text, icon)
    elif vis_text:
        c_text, c_icon = vis_text, condition_icon(vis_text, icon)
    else:
        c_text, c_icon = sky_text, calculate_sky_icon(sky, isDayTime, icon)

    # A thunderstorm replaces the precipitation, except that current conditions
    # leave out one that is only possible
    if storm_text and not (is_current and storm_text != "thunderstorm"):
        if precip_text or has_lightning:
            c_text = storm_text
    elif precip_text:
        c_text = ["and", precip_text, wind_text] if wind_text else precip_text
    if precip_icon or has_lightning:
        c_icon = storm_icon or precip_icon

    return c_text, c_icon
