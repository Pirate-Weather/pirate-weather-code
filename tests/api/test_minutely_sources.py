"""Source priority and fallbacks in the minutely block.

``build_minutely_block`` picks intensity, probability and precip type from
whichever models are present for a location. These tests pin the fallback paths
that decide which model a user's minutely forecast actually comes from.
"""

import numpy as np
import pytest

from API.constants.api_const import PRECIP_IDX
from API.constants.forecast_const import DATA_MINUTELY
from API.constants.model_const import (
    DWD_MOSMIX,
    ECMWF,
    GEFS,
    GFS,
    HRRR_SUBH,
    LIBREWXR,
    NBM,
    REPS,
)
from API.minutely.builder import build_minutely_block
from API.PirateMinutelyText import calculate_minutely_text
from API.utils.precip import dbz_to_rate

MINUTES = np.arange(0, 61 * 60, 60, dtype=float)

# Minutely snow intensity is reported as snow depth at a 10:1 ratio.
SNOW_RATIO = 10


def _source_array(model, fill=0.0, **columns):
    """Return a 61-minute model array with a time column and ``columns`` set."""
    data = np.full((len(MINUTES), max(model.values()) + 2), fill)
    data[:, 0] = MINUTES
    for name, value in columns.items():
        data[:, model[name]] = value
    return data


def _build(source_list, lat, lon, **inputs):
    """Run build_minutely_block with only the given model inputs."""
    kwargs = {
        "hrrr_subh_data": None,
        "hrrr_merged": None,
        "nbm_data": None,
        "dwd_mosmix_data": None,
        "gefs_data": None,
        "gfs_data": None,
        "ecmwf_data": None,
        "era5_data": None,
    }
    kwargs.update(inputs)
    return build_minutely_block(
        minute_array_grib=MINUTES,
        source_list=source_list,
        prep_intensity_unit=1.0,
        version=2,
        lat=lat,
        lon=lon,
        **kwargs,
    )


def _column(minutely, name):
    return minutely[:, DATA_MINUTELY[name]]


def test_no_sources_returns_dry_minutely_block():
    """A location with no minutely-capable model must still produce a full,
    dry minutely block rather than crashing the request.
    """
    minute_items = _build([], lat=40.7, lon=-74.0)[2]

    assert len(minute_items) == 61
    assert {item["precipIntensity"] for item in minute_items} == {0.0}
    assert {item["precipType"] for item in minute_items} == {"none"}


def test_dwd_without_rr1c_falls_back_to_ecmwf():
    """DWD MOSMIX stations without RR1c (precip) must not blank minutely
    precipitation; the ECMWF intensity is used instead, matching hourly.
    """
    dwd = _source_array(DWD_MOSMIX, fill=1.0, accum=np.nan, temp=300.0, ptype=0.0)
    ecmwf = _source_array(ECMWF, intensity=0.001)  # m/s -> 3.6 mm/h

    minutely = _build(
        ["dwd_mosmix", "ecmwf_ifs"],
        lat=-22.9,
        lon=-43.2,
        dwd_mosmix_data=dwd,
        ecmwf_data=ecmwf,
    )[0]

    np.testing.assert_allclose(_column(minutely, "intensity"), 3.6)


def test_ai_models_override_hrrr_subh_and_nbm():
    """With prioritize_ai_models, the AI ensemble must supply amount, chance,
    error and type even where HRRR sub-hourly and NBM (both saying rain) exist.
    """
    hrrr_subh = _source_array(HRRR_SUBH, temp=10.0, rain=1.0, refc=30.0)
    nbm = _source_array(NBM, accum=9.0, prob=10.0, rain=1.0)
    aigefs = _source_array(GEFS, accum=0.5, prob=0.8, error=0.3, snow=1.0)

    minutely = _build(
        ["hrrrsubh", "nbm", "gefs"],
        lat=49.2827,
        lon=-123.1207,
        hrrr_subh_data=hrrr_subh,
        nbm_data=nbm,
        gefs_data=aigefs,
        prioritize_ai_models=True,
    )[0]

    np.testing.assert_allclose(_column(minutely, "intensity"), 0.5)
    np.testing.assert_allclose(_column(minutely, "prob"), 0.8)
    np.testing.assert_allclose(_column(minutely, "error"), 0.3)
    np.testing.assert_allclose(_column(minutely, "snow_intensity"), 0.5 * SNOW_RATIO)
    np.testing.assert_allclose(_column(minutely, "rain_intensity"), 0.0)


def test_canada_uses_reps_probability_with_nbm_amounts():
    """In Canada the chance of precipitation comes from REPS while the amount
    still comes from NBM.
    """
    nbm = _source_array(NBM, prob=35.0, accum=1.25, rain=1.0)
    reps = _source_array(REPS, prob=0.8)

    minutely = _build(
        ["reps", "nbm"],
        lat=49.2827,
        lon=-123.1207,
        nbm_data=nbm,
        reps_data=reps,
    )[0]

    np.testing.assert_allclose(_column(minutely, "prob"), 0.8)
    np.testing.assert_allclose(_column(minutely, "intensity"), 1.25)
    np.testing.assert_allclose(_column(minutely, "rain_intensity"), 1.25)


def test_aigefs_precip_type_falls_back_to_temperature():
    """AIGEFS has no precip-type channels, so its type must come from the
    GFS temperature (-5 C -> snow) instead of defaulting to rain.
    """
    aigefs = _source_array(GEFS, fill=np.nan, accum=0.4, prob=0.8)
    gfs = _source_array(GFS, fill=np.nan, temp=-5.0)

    minutely = _build(
        ["gefs", "gfs"],
        lat=45.0,
        lon=-75.0,
        gefs_data=aigefs,
        gfs_data=gfs,
        prioritize_ai_models=True,
    )[0]

    np.testing.assert_allclose(_column(minutely, "snow_intensity"), 0.4 * SNOW_RATIO)
    np.testing.assert_allclose(_column(minutely, "rain_intensity"), 0.0)


@pytest.mark.parametrize(
    ("source", "model", "lat", "lon", "rate", "pellets", "freezing_rain"),
    [
        # CICEP and CFRZR components, as GFS, GEFS, HRRR, RRFS and NBM store them
        ("gfs", GFS, 40.0, -75.0, {"refc": 30.0}, {"ice": 1.0}, {"freezing_rain": 1.0}),
        # GRIB table 4.201 (ECMWF and ERA5): 8 ice pellets, 3 freezing rain
        (
            "ecmwf_ifs",
            ECMWF,
            40.0,
            -75.0,
            {"intensity": 0.001},
            {"ptype": 8.0},
            {"ptype": 3.0},
        ),
        # WMO 4677 (DWD MOSMIX): 79 ice pellets, 66 freezing rain
        (
            "dwd_mosmix",
            DWD_MOSMIX,
            52.5,
            13.4,
            {"accum": 1.0},
            {"ptype": 79.0},
            {"ptype": 66.0},
        ),
    ],
)
def test_ice_pellets_are_sleet_and_freezing_rain_is_ice(
    source, model, lat, lon, rate, pellets, freezing_rain
):
    """Regression: the component, GRIB 4.201 and WMO 4677 mappings put ice
    pellets in PRECIP_IDX["ice"] and freezing rain in PRECIP_IDX["sleet"], so
    these sources showed ice pellets as "Freezing Rain" and freezing rain as
    "Sleet", the reverse of the Canadian models. Ice pellets must be sleet and
    freezing rain ice (Freezing Rain), in both the hourly and minutely blocks.
    """
    from API.constants.api_const import PRECIP_IDX
    from tests.helpers.model_arrays import hourly_inputs

    data_name = "ecmwf" if source == "ecmwf_ifs" else source
    for columns, expected in ((pellets, "sleet"), (freezing_rain, "ice")):
        data = _source_array(model, temp=-3.0, **rate, **columns)

        inputs = hourly_inputs(
            lat=lat, lon=lon, source_list=[source], **{data_name: data[:2]}
        )
        assert inputs["prcipType_inputs"][0, 0] == PRECIP_IDX[expected]

        minute_items = _build(
            [source], lat=lat, lon=lon, **{f"{data_name}_data": data}
        )[2]
        assert {item["precipType"] for item in minute_items} == {expected}


def test_librewxr_radar_takes_precedence_inside_coverage():
    """The LibreWXR radar composite must drive minutely intensity wherever it
    has coverage and hand back to the models (here HRRR sub-hourly) where it is
    NaN. A precedence slip would silently replace observed radar with a model
    forecast, or blank the minutely block outside radar coverage.
    """
    hrrr_subh = _source_array(HRRR_SUBH, temp=10.0, rain=1.0, refc=20.0)
    librewxr = _source_array(LIBREWXR, refc=np.nan)
    librewxr[:31, LIBREWXR["refc"]] = 40.0

    minutely = _build(
        ["hrrrsubh", "librewxr"],
        lat=40.7,
        lon=-74.0,
        hrrr_subh_data=hrrr_subh,
        librewxr_data=librewxr,
    )[0]

    rain = np.full(61, "rain")
    radar_rate = dbz_to_rate(np.full(61, 40.0), rain)[0]
    hrrr_rate = dbz_to_rate(np.full(61, 20.0), rain)[0]
    intensity = _column(minutely, "intensity")
    assert intensity[:31] == pytest.approx(radar_rate)
    assert intensity[31:] == pytest.approx(hrrr_rate)


@pytest.mark.parametrize(
    ("models", "lat", "lon", "expected", "temperature_source"),
    [
        ({"hrrrsubh": (HRRR_SUBH, 10.0, 0.0)}, 40.7, -74.0, "rain", "hrrrsubh"),
        # A reported case: 1.35 C over a -6 C dew point (wet bulb about -2 C)
        # with light echoes HRRR did not type was called sleet by the old
        # +/-1 C air-temperature band.
        ({"hrrrsubh": (HRRR_SUBH, 0.5, -6.0)}, 40.7, -74.0, "snow", "hrrrsubh"),
        # Outside HRRR every untyped echo used to be rain, even at -20 C
        (
            {"dwd_mosmix": (DWD_MOSMIX, -20.0, -22.0)},
            59.9,
            10.75,
            "snow",
            "dwd_mosmix",
        ),
        # HRRR supplies the (empty) type but no temperature, so GFS types the
        # echo and must be listed in flags.sources although it supplied
        # neither the type nor the intensity.
        (
            {
                "hrrrsubh": (HRRR_SUBH, np.nan, np.nan),
                "gfs": (GFS, -8.0, -10.0),
            },
            40.7,
            -74.0,
            "snow",
            "gfs",
        ),
    ],
)
def test_librewxr_echo_without_model_precip_is_typed_by_wet_bulb(
    models, lat, lon, expected, temperature_source
):
    """Radar echoes the models did not forecast must still appear as
    precipitation, typed rain or snow by the 2 m wet bulb of the first model
    with a temperature at the point, and that model must be reported as a
    source. Dropping the echoes would hide observed precipitation from the
    minutely block and ``currently``; typing them by a fixed rule or a
    near-freezing sleet band shows rain or sleet in dry, sub-freezing air.
    """
    model_input = {
        "hrrrsubh": "hrrr_subh_data",
        "dwd_mosmix": "dwd_mosmix_data",
        "gfs": "gfs_data",
    }
    inputs = {
        model_input[source]: _source_array(model, temp=temp, dew=dew)
        for source, (model, temp, dew) in models.items()
    }
    used_sources = set()

    minute_items = _build(
        [*models, "librewxr"],
        lat=lat,
        lon=lon,
        librewxr_data=_source_array(LIBREWXR, refc=35.0),
        used_sources=used_sources,
        **inputs,
    )[2]

    assert minute_items[0]["precipType"] == expected
    assert minute_items[0]["precipIntensity"] > 0
    assert {"librewxr", temperature_source} <= used_sources


def test_librewxr_echo_is_typed_when_the_model_type_has_a_gap():
    """A gap in the model's type (one missing minute blanks all 61) must not
    hide observed rain: the response had an intensity without a type, a
    rainIntensity of 0, and a summary saying the forecast was unavailable. Radar
    echoes are typed by temperature, and minutes the radar sees as dry have the
    type none. Without radar the gap must stay missing, not become dry.
    """
    nbm = _source_array(NBM, temp=10.0, dew=8.0, accum=1.0, prob=80.0, rain=1.0)
    nbm[30, NBM["rain"]] = np.nan
    radar = _source_array(LIBREWXR, refc=0.0)
    radar[:20, LIBREWXR["refc"]] = 35.0

    def build(radar):
        block = _build(
            ["nbm", "librewxr"],
            lat=40.7,
            lon=-74.0,
            nbm_data=nbm,
            librewxr_data=radar,
        )
        return block[0], block[3], block[4]

    minutely, minutes, type_index = build(radar)
    assert [minute["precipType"] for minute in minutes] == ["rain"] * 20 + ["none"] * 41
    assert (_column(minutely, "rain_intensity")[:20] > 0).all()
    assert {minute["precipIntensity"] for minute in minutes[20:]} == {0.0}
    assert (type_index[:20] == PRECIP_IDX["rain"]).all()
    text, icon = calculate_minutely_text(minutes, "cloudy", "darksky")
    assert (text[0], icon) == ("stopping-in", "rain")

    # Radar that ends within the hour: the minutes after it are still unknown
    radar[40:, LIBREWXR["refc"]] = np.nan
    _, minutes, _ = build(radar)
    assert [minute["precipType"] for minute in minutes[:40]] == ["rain"] * 20 + [
        "none"
    ] * 20
    assert all(np.isnan(minute["precipType"]) for minute in minutes[40:])
    assert calculate_minutely_text(minutes, "cloudy", "darksky")[1] == "none"


def test_librewxr_lightning_without_radar_leaves_the_model_minutely_unchanged():
    """Regression: a point with satellite lightning but no radar reads LibreWXR
    for its lightning columns. That must not count as radar coverage: it turned
    off the models' small-value filter, so drizzle below the noise threshold
    showed up in minutely intensity across most of the globe.
    """
    # Below PRECIP_NOISE_THRESHOLD_MMH (0.01 mm/h)
    gfs = _source_array(GFS, intensity=0.005, rain=1.0)
    gefs = _source_array(GEFS, prob=0.05, error=0.005, rain=1.0)
    lightning_only = _source_array(LIBREWXR, refc=np.nan)
    lightning_only[:, LIBREWXR["lightning_dist"]] = np.inf
    lightning_only[:, LIBREWXR["lightning_count"]] = 0.0

    without = _build(
        ["gfs", "gefs"], lat=-15.0, lon=-50.0, gfs_data=gfs, gefs_data=gefs
    )
    with_lightning = _build(
        ["gfs", "gefs", "librewxr"],
        lat=-15.0,
        lon=-50.0,
        gfs_data=gfs,
        gefs_data=gefs,
        librewxr_data=lightning_only,
    )
    # The minute items are what the noise filter applies to
    assert with_lightning[2] == without[2]
    assert without[2][0]["precipIntensity"] == 0


def test_reps_rows_without_time_do_not_blank_minutes_inside_its_span():
    """Regression: merged arrays start at local midnight, so a model without
    short-term history (REPS) has NaN times before its first lead and after its
    last. Those rows broke np.interp's search, and minute 0 of the Canadian
    chance and error came back missing although REPS had both hours around it.
    An hour blanked inside the span must still stay missing, not be bridged.
    """
    hour = 3600.0
    midnight = 1793664000.0
    reps = np.zeros((199, max(REPS.values()) + 1))
    reps[:, 0] = midnight + hour * np.arange(199)
    reps[:, REPS["prob"]] = 0.8
    reps[:, REPS["error"]] = 0.4
    # The REPS run covers rows 10-79 (its 72 h of leads); the rest have no time
    reps[:10, 0] = np.nan
    reps[80:, 0] = np.nan
    minutes = midnight + 11 * hour + 15 * 60 + 60 * np.arange(61)

    def build(reps_data):
        return build_minutely_block(
            minute_array_grib=minutes,
            source_list=["reps"],
            hrrr_subh_data=None,
            hrrr_merged=None,
            nbm_data=None,
            dwd_mosmix_data=None,
            gefs_data=None,
            gfs_data=None,
            ecmwf_data=None,
            era5_data=None,
            prep_intensity_unit=1.0,
            version=2,
            lat=45.42,
            lon=-75.69,
            reps_data=reps_data,
        )[0]

    minutely = build(reps)
    np.testing.assert_allclose(_column(minutely, "prob"), 0.8)
    np.testing.assert_allclose(_column(minutely, "error"), 0.4)

    # Hour 12 missing for every variable (the reader blanks its time too):
    # the minutes next to it have no value, as in the hourly block.
    gap = reps.copy()
    gap[12, :] = np.nan
    minutely = build(gap)
    assert np.isnan(_column(minutely, "prob")).all()
    assert np.isnan(_column(minutely, "error")).all()
