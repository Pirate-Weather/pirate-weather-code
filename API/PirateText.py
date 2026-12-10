# %% Script to contain the functions that can be used to generate the text summary of the forecast data for Pirate Weather
import math

from API.constants.shared_const import MISSING_DATA
from API.constants.text_const import (
    DEFAULT_POP,
    DEFAULT_VISIBILITY,
)
from API.PirateTextHelper import (
    calculate_precip_text,
    calculate_sky_text,
    calculate_thunderstorm_text,
    calculate_vis_text,
    calculate_wind_text,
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

    Parameters:
    - hourObject (dict): A dictionary containing hourly forecast data (in SI units).
        Expected keys include: precipType, cloudCover, windSpeed, temperature/temperatureHigh,
        humidity, visibility, cape, smoke, dewPoint, precipProbability,
        precipAccumulation, snowAccumulation, sleetAccumulation,
        liquidIntensity, snowIntensity, iceIntensity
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

    c_text = c_icon = precipText = precipIcon = windText = windIcon = skyText = (
        skyIcon
    ) = visText = visIcon = None

    # Get key values from the hourObject
    precipType = hourObject["precipType"]
    cloudCover = hourObject["cloudCover"]
    wind = hourObject["windSpeed"]

    # If time machine, no humidity data, so set to 0
    if "humidity" not in hourObject:
        humidity = MISSING_DATA
    else:
        humidity = hourObject["humidity"]

    # If type is current precipitation probability should always be 1 otherwise if it exists in the hourObject use it otherwise use 1
    if type == "current":
        pop = DEFAULT_POP
    else:
        pop = hourObject.get("precipProbability", DEFAULT_POP)

    # If temperature exists in the hourObject then use it otherwise use the high temperature
    if "temperature" in hourObject:
        temp = hourObject["temperature"]
    else:
        temp = hourObject["temperatureHigh"]

    # If visibility exists in the hourObject then use it otherwise use the default
    vis = hourObject.get("visibility", DEFAULT_VISIBILITY)

    # If cape exists in the hourObject then use it otherwise -999
    cape = hourObject.get("cape", MISSING_DATA)

    # If smoke exists in the hour object then use it otherwise -999
    smoke = hourObject.get("smoke", MISSING_DATA)

    # If dewPoint exists in the hour object then use it otherwise -999
    dewPoint = hourObject.get("dewPoint", MISSING_DATA)

    # Additional stability/moisture indices for thunderstorm detection
    liftedIndex = hourObject.get("liftedIndex", None)
    cin = hourObject.get("convectiveInhibition", None)
    verticalVelocity = hourObject.get("verticalVelocity", None)
    kIndex = hourObject.get("kIndex", None)

    # If we missing or incomplete data then return clear icon/text instead of calculating
    if all(math.isnan(v) for v in (temp, wind, vis, cloudCover, humidity, dewPoint)):
        return "unavailable", "none"

    # Extract liquidAccumulation, snowAccum, sleetAccum from hourObject
    rainAccum = hourObject.get("liquidAccumulation", 0.0)
    snowAccum = hourObject.get("snowAccumulation", 0.0)
    sleetAccum = hourObject.get("sleetAccumulation", 0.0)

    # Calculate the text/icon for precipitation, wind, visibility, sky cover, humidity and thunderstorms
    precipText, precipIcon = calculate_precip_text(
        precipType,
        type,
        rainAccum,
        snowAccum,
        sleetAccum,
        pop,
        icon,
        "both",
        isDayTime=isDayTime,
        # provide per-type intensities when available (mm/h)
        eff_rain_intensity=hourObject.get("rainIntensity"),
        eff_snow_intensity=hourObject.get("snowIntensity"),
        eff_ice_intensity=hourObject.get("iceIntensity"),
    )

    # Current conditions describe what is happening now, so they carry no
    # "possible" hedge. Current summaries fix the chance of precipitation at 1,
    # so "possible" here only marks an intensity below the icon threshold
    # (0.02 mm/h liquid, 0.2 mm/h snow): mostly nowcast noise, reported as no
    # precipitation, as the legacy current summary does. Nearby observed
    # lightning still turns it into a thunderstorm below.
    precip_detected = precipText is not None or precipIcon is not None
    if (
        type == "current"
        and precipText is not None
        and precipText.startswith("possible-")
    ):
        precipText = precipIcon = None

    windText, windIcon = calculate_wind_text(wind, icon, "both")
    visText, visIcon = calculate_vis_text(
        vis, temp, dewPoint, wind, smoke, icon, "both"
    )
    # Thunderstorms only ever replace precipitation text or its icon, so a dry
    # hour (most of them) skips the stability scoring
    thuText = thuIcon = None
    lightning_override = False
    if precipText is not None or precipIcon is not None:
        thuText, thuIcon = calculate_thunderstorm_text(
            cape,
            mode="both",
            pop=pop,
            icon=icon,
            is_day=isDayTime,
            lifted_index=liftedIndex,
            cin=cin,
            vertical_velocity=verticalVelocity,
            k_index=kIndex,
            dewpoint=dewPoint,
            temperature=temp,
        )
    # Observed lightning overrides the stability score, including for
    # precipitation too light to report on its own
    if lightning_nearby and precip_detected:
        thuText = thuIcon = "thunderstorm"
        lightning_override = True
    skyText, skyIcon = calculate_sky_text(cloudCover, isDayTime, icon, "both")

    # If there is precipitation text use that and join with wind texts if they exist
    if precipText is not None or lightning_override:
        # If there are thunderstorms then use that text instead of the precipitation text unless it's a current summary and the thunderstorm text is just "possible thunderstorms"
        if thuText is not None and not (type == "current" and "possible" in thuText):
            c_text = thuText
        elif windText is not None:
            c_text = ["and", precipText, windText]
        else:
            c_text = precipText
    # If there is visibility text then use that
    elif visText is not None and windText is None:
        c_text = visText
    # If there is wind text use that. If the skies are clear then just use the wind text
    elif windText is not None:
        if skyText == "clear":
            c_text = windText
        else:
            c_text = ["and", windText, skyText]
    else:
        c_text = skyText

    # If precipitation icon use that unless there are thunderstorms occurring.
    # Very light rain has text but no icon; observed lightning still shows its icon
    if precipIcon is not None or lightning_override:
        if thuIcon is not None:
            c_icon = thuIcon
        else:
            c_icon = precipIcon
    # If visibility icon use that
    elif visIcon is not None and windIcon is None:
        c_icon = visIcon
    # If wind icon use that
    elif windIcon is not None:
        c_icon = windIcon
    # Otherwise use the sky icon
    else:
        c_icon = skyIcon

    # If we somehow have no text
    if c_text is None:
        c_text = "clear"

    # If we somehow have no icon
    if c_icon is None:
        if isDayTime:
            c_icon = "clear-day"
        else:
            c_icon = "clear-night"

    return c_text, c_icon
