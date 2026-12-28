# Constants for text generation in Pirate Weather

# Cloud cover thresholds (% as fraction)
CLOUD_COVER_THRESHOLDS = {
    "cloudy": 0.875,
    "mostly_cloudy": 0.625,
    "partly_cloudy": 0.375,
    "mostly_clear": 0.125,
    "clear": 0.0,
}

# Precipitation intensity thresholds (mm/h liquid equivalent)
PRECIP_INTENSITY_THRESHOLDS = {
    "light": 0.4,
    "mid": 2.5,
    "heavy": 10.0,
}

# Snow intensity thresholds (mm/h of snow)
SNOW_INTENSITY_THRESHOLDS = {
    "light": 1.30,
    "mid": 8.30,
    "heavy": 33.30,
}

# Icon thresholds for precipitation accumulation
HOURLY_SNOW_ACCUM_ICON_THRESHOLD_MM = 0.2  # In snow units (mm of snow)
HOURLY_PRECIP_ACCUM_ICON_THRESHOLD_MM = 0.02  # (mm liquid)
DAILY_SNOW_ACCUM_ICON_THRESHOLD_MM = 5.0  # In snow units (mm of snow)
DAILY_PRECIP_ACCUM_ICON_THRESHOLD_MM = 1.0  # (mm liquid)

# Text thresholds for precipitation accumulation (only rain/sleet)
DAILY_PRECIP_ACCUM_TEXT_THRESHOLD_MM = 0.2  # (mm rain/sleet)
# Day/night (half-day) summaries need slightly more rain/sleet before mentioning it
HALF_DAY_PRECIP_ACCUM_TEXT_THRESHOLD_MM = 0.25  # (mm rain/sleet)

# Visibility thresholds (metres)
FOG_THRESHOLD_METERS = 1000
DENSE_FOG_THRESHOLD_METERS = 500
MIST_THRESHOLD_METERS = 5000
# PM2.5 from which low visibility is smoke (µg/m³)
SMOKE_CONCENTRATION_THRESHOLD_UGM3 = 25
# Temperature less dew point up to which low visibility is fog or mist (°C). Drier air
# is haze.
TEMP_DEWPOINT_SPREAD_FOR_FOG = 2
TEMP_DEWPOINT_SPREAD_FOR_MIST = 3
# Fog is only reported when likely precipitation is too light to reduce the visibility
# itself (mm/h, snow using a 10:1 ratio)
FOG_MAX_LIQUID_INTENSITY = 0.02
FOG_MAX_SNOW_INTENSITY = 0.2

# Wind thresholds (m/s)
WIND_THRESHOLDS = {
    "light": 6.7056,
    "mid": 10.0,
    "heavy": 17.8816,
}
# Hourly gusts from here are "very windy" whatever the mean wind (m/s)
WIND_GUST_HEAVY_THRESHOLD = 25.0

# Hours of wind, fog, mist, haze or smoke that a part of the day needs to have it named
# there, or half of a shorter part. One hour of dense fog or very strong wind is enough.
CONDITION_MIN_HOURS = 3
# "Windy" is said beside "very windy" when it covers at least this many times its parts of
# the day, or days of a week. "Very windy until night. Windy throughout the day" says
# little more than its start.
MILDER_CONDITION_MIN_SHARE = 2
# A day that is windy in every part is "very windy throughout the day" from this many parts
# with such an hour. One violent hour isn't enough.
VERY_WINDY_DAY_MIN_PARTS = 2

# What a missing visibility (metres) and chance of precipitation (0 to 1) count as
DEFAULT_VISIBILITY = 10000
DEFAULT_POP = 1
# Chance from which precipitation is likely rather than "possible"
PRECIP_PROB_THRESHOLD = 0.25

# CAPE thresholds (J/kg)
CAPE_THRESHOLDS = {
    "low": 500,
    "high": 2500,
}

# Lifted Index thresholds (K) — more negative = more unstable
LI_THRESHOLDS = {
    "low": 0,  # Marginally unstable; isolated thunderstorms possible
    "high": -6,  # Very unstable; thunderstorms likely
}

# Convective Inhibition thresholds (J/kg, negative by convention)
CIN_THRESHOLDS = {
    "low": -50,  # Moderate cap; reduces but does not prevent convection
    "high": -200,  # Strong cap; suppresses convection
}

# Vertical velocity (omega) thresholds (Pa/s) — negative = upward motion
VV_THRESHOLDS = {
    "strong_upward": 0.5,  # Forced ascent that can confirm a marginal storm signal
}

# K Index thresholds
KI_THRESHOLDS = {
    "low": 20,  # Isolated thunderstorms possible
    "high": 35,  # Numerous thunderstorms likely
}

# Temperature–dewpoint spread (°C) above which the atmosphere is
# considered too dry for thunderstorms.
DEWPOINT_DEPRESSION_FOR_STORM = {
    "low": 12,
    "high": 20,
}

# Thunderstorm score, 0 to 100, from which one is certain or possible
THUNDERSTORM_SCORE = {
    "thunderstorm": 60.0,
    "possible": 30.0,
}
# The points each stability index adds to the score at most, 100 in total
THUNDERSTORM_POINTS = {
    "cape": 35.0,
    "lifted_index": 25.0,
    "k_index": 20.0,
    "vertical_velocity": 20.0,
}
# Without at least CAPE's worth of points there is too little data to score
THUNDERSTORM_MIN_POINTS = 35.0
# What the score is multiplied by: a strong cap leaves this share of it, a cap between the
# two CIN thresholds takes off up to this share, and so does dry air
THUNDERSTORM_STRONG_CAP_SHARE = 0.10
THUNDERSTORM_MODERATE_CAP_REDUCTION = 0.70
THUNDERSTORM_DRY_AIR_REDUCTION = 0.80
# From this chance of precipitation the score counts in full. At PRECIP_PROB_THRESHOLD
# only the minimum share does.
THUNDERSTORM_FULL_POP = 0.7
THUNDERSTORM_MIN_POP_SHARE = 0.2

LIQUID_DENSITY_CONVERSION = 1000
# Snow depth is compared as a liquid equivalent using a 10:1 ratio
SNOW_TO_LIQUID_RATIO = 10

# Snow density and snow height calculation constants
SNOW_DENSITY_CONST = {
    "max_kelvin": 275.65,
    "low_temp_threshold": 260.15,
    "density_base": 500,
    "low_temp_exp_coeff": 0.904,
    "low_temp_exp_factor": 0.008,
    "wind_exp": 1.7,
    "high_temp_exp_coeff": 0.951,
    "high_temp_exp_factor": 0.008,
    "high_temp_power_base": 278.15,
    "high_temp_power_exp": -1.15,
    "high_temp_exp_factor2": 1.4,
    "min_density": 50,
}

# Accumulation (mm) from which an expected amount with a zero lower bound is
# shown as a "1–N" range instead of "< N" (#510)
LESS_THAN_TOLERANCE = 50

# %% Day, next 24 hours and day/night summaries

# Longest windows that are summarised (hours); anything longer is "unavailable". The
# extra hour allows for the day clocks fall back.
MAX_HOURS = 25
MAX_HALF_DAY_HOURS = 13

# Precipitation that reaches every period is only described as lasting "throughout the
# day" when each period is wet for at least this fraction of its hours. One wet hour per
# period would otherwise read as all-day rain.
PERSISTENT_PRECIP_PERIOD_FRACTION = 0.5
# Below that, precipitation falling in less than this fraction of all hours is
# "occasional"; otherwise a few long spells are "periods of" precipitation and anything
# choppier is "intermittent".
INTERMITTENT_PRECIP_MIN_FRACTION = 1 / 3
PERIODS_OF_PRECIP_MAX_SPELLS = 3
PERIODS_OF_PRECIP_MIN_SPELL_HOURS = 3
# Precipitation that runs from the start of the window is "tapering off" when its amount
# doesn't rise over its last TAPERING_OFF_HOURS hours and the last hour has at most
# TAPERING_OFF_END_FRACTION of the spell's peak hourly amount.
TAPERING_OFF_HOURS = 3
TAPERING_OFF_END_FRACTION = 0.5

# The "of-expected" sentence names one precipitation type. When several fall, the first
# of these that is exceeded is shown (mm; snow as depth): even a little freezing rain or
# sleet is hazardous, then a large amount of snow, then of rain. Otherwise the type with
# the most liquid-equivalent accumulation.
EXPECTED_ACCUM_TYPE_MIN_MM = {"ice": 1, "snow": 50, "rain": 10}
# The sentence is only added once the shown type reaches these amounts (mm).
EXPECTED_ACCUM_SENTENCE_MIN_MM = {
    "rain": 15,
    "ice": 1,
    "snow": 10,
}
# A smaller spread, in the unit shown, is no range
EXPECTED_ACCUM_MIN_SPREAD = 0.01
MM_PER_INCH = 25.4
MM_PER_CENTIMETER = 10

# Cloud cover transitions (clearing / increasing / becoming).
# HRRR, HRDPS and similar models can spike for an hour or two (100 -> 0 -> 14 -> 100), so
# hourly cloud cover is smoothed with a centred rolling median that removes spikes of up
# to two hours but keeps the edge of a real change.
CLOUD_SMOOTHING_HOURS = 5
# A transition needs the cloud level to change by at least this many levels (e.g. partly
# cloudy to overcast) between the start and end of the window.
CLOUD_TRANSITION_MIN_LEVELS = 2
# A change spread over at least this many hours is a trend ("increasing clouds",
# "clearing"); a quicker step change is "X becoming Y".
CLOUD_TREND_MIN_HOURS = 6
# Hour-to-hour movement against the trend (fraction of sky) that is still treated as part
# of a steady trend.
CLOUD_TREND_REVERSAL_TOLERANCE = 0.1
# Periods split between two neighbouring cloud levels are "generally" the more common
# level when it covers at least this fraction of the hours, otherwise "X to Y".
GENERALLY_CLOUD_MIN_FRACTION = 0.75

# %% Week summaries

# Days of a forecast's week, today and the same weekday next week included
FORECAST_DAYS = 8
WEEK_MAX_SENTENCES = 3
# A week names wind, fog, mist, haze or smoke lasting at least this many days, or one day
# when it is severe
WEEK_CONDITION_MIN_DAYS = 2
# Certain thunderstorms lead the week from this share of its days with precipitation.
# Below it they are "possible".
WEEK_THUNDERSTORM_MIN_SHARE = 0.5
# From this many main types of its days' precipitation a week is mixed
WEEK_MIXED_PRECIP_MIN_TYPES = 3
# Highs that all fall within this range (°C) are "steady around" their mean rather than
# rising, falling, peaking or valleying.
STEADY_TEMPERATURE_RANGE_C = 2
