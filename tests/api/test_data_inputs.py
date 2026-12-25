"""Model data preparation for the hourly block: input stacking, length
normalization, and Kelvin to Celsius conversion."""

import numpy as np
import pytest

from API.constants.api_const import PRECIP_IDX
from API.constants.model_const import (
    ECMWF,
    ERA5,
    GDPS,
    GEPS,
    GFS,
    HRDPS,
    REPS,
    RTMA,
    URMA,
)
from API.data_inputs import prepare_data_inputs

# Importing responseLocal only touches the network when STAGE is TESTING/TM_TESTING.
from API.responseLocal import convert_data_to_celsius


def test_prepare_data_inputs_normalizes_short_era5_series_to_num_hours():
    """Regression for #624: extended time machine requests can get an ERA5 slice
    shorter than num_hours; every input must still be num_hours long (padded
    with NaN) so the hourly block does not fail on mismatched shapes."""
    num_hours = 49
    source_hours = 25
    era5_merged = np.full((source_hours, max(ERA5.values()) + 1), np.nan)

    era5_merged[:, ERA5["precipitation_type"]] = np.arange(source_hours)
    era5_merged[:, ERA5["large_scale_rain_rate"]] = 0.001
    era5_merged[:, ERA5["convective_rain_rate"]] = 0.002
    era5_merged[:, ERA5["large_scale_snowfall_rate_water_equivalent"]] = 0.0
    era5_merged[:, ERA5["convective_snowfall_rate_water_equivalent"]] = 0.0
    era5_merged[:, ERA5["2m_temperature"]] = 1.0
    era5_merged[:, ERA5["2m_dewpoint_temperature"]] = 0.0
    era5_merged[:, ERA5["mean_sea_level_pressure"]] = 101325.0
    era5_merged[:, ERA5["10m_u_component_of_wind"]] = 1.0
    era5_merged[:, ERA5["10m_v_component_of_wind"]] = 1.0
    era5_merged[:, ERA5["instantaneous_10m_wind_gust"]] = 2.0
    era5_merged[:, ERA5["total_cloud_cover"]] = 0.5
    era5_merged[:, ERA5["downward_uv_radiation_at_the_surface"]] = 100.0
    era5_merged[:, ERA5["total_column_ozone"]] = 0.25
    era5_merged[:, ERA5["total_precipitation"]] = 0.001
    era5_merged[:, ERA5["prob"]] = 75.0
    era5_merged[:, ERA5["surface_solar_radiation_downwards"]] = 120.0
    era5_merged[:, ERA5["convective_available_potential_energy"]] = 50.0
    era5_merged[:, ERA5["surface_pressure"]] = 100000.0

    inputs = prepare_data_inputs(
        source_list=["era5"],
        nbm_merged=None,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=None,
        gefs_merged=None,
        gfs_merged=None,
        era5_merged=era5_merged,
        extra_vars=[],
        num_hours=num_hours,
        lat=40.0,
        lon=-75.0,
    )

    assert inputs["InterThour_inputs"]["era5_ptype"].shape == (num_hours,)
    assert inputs["prcipIntensity_inputs"].shape == (num_hours, 1)
    assert inputs["prcipProbability_inputs"].shape == (num_hours, 1)
    assert inputs["prcipType_inputs"].shape == (num_hours, 1)
    assert inputs["temperature_inputs"].shape[0] == num_hours
    assert inputs["era5_rain_intensity"].shape == (num_hours,)

    assert np.allclose(
        inputs["InterThour_inputs"]["era5_ptype"][:source_hours],
        np.arange(source_hours),
    )
    assert np.isnan(inputs["InterThour_inputs"]["era5_ptype"][source_hours:]).all()
    assert np.allclose(inputs["prcipProbability_inputs"][:source_hours, 0], 0.75)
    assert np.isnan(inputs["prcipProbability_inputs"][source_hours:, 0]).all()
    assert np.isnan(inputs["temperature_inputs"][source_hours:, 0]).all()
    assert np.isnan(inputs["era5_rain_intensity"][source_hours:]).all()


def test_time_machine_prefers_era5_and_fills_its_gaps_from_gfs():
    """Protect the time-machine source merge: where ERA5 has an hour it must win
    over GFS (reanalysis over model history), and the hours ERA5 hasn't reached
    yet (NaN rows from the archive) must come from GFS rather than staying empty
    or sending the request to Google. Precipitation intensity and type must stay
    on the same source each hour, and feels-like must not take GFS's apparent
    temperature for an ERA5 hour.
    """
    num_hours, era5_hours = 48, 30
    era5_merged = np.full((num_hours, max(ERA5.values()) + 1), np.nan)
    era5_merged[:, 0] = np.arange(num_hours) * 3600
    covered = slice(0, era5_hours)
    era5_merged[covered, ERA5["2m_temperature"]] = 290.0
    era5_merged[covered, ERA5["2m_dewpoint_temperature"]] = 280.0
    era5_merged[covered, ERA5["mean_sea_level_pressure"]] = 101000.0
    era5_merged[covered, ERA5["surface_pressure"]] = 95000.0
    era5_merged[covered, ERA5["10m_u_component_of_wind"]] = 1.0
    era5_merged[covered, ERA5["10m_v_component_of_wind"]] = 1.0
    era5_merged[covered, ERA5["instantaneous_10m_wind_gust"]] = 3.0
    era5_merged[covered, ERA5["total_cloud_cover"]] = 0.25
    era5_merged[covered, ERA5["convective_available_potential_energy"]] = 111.0
    era5_merged[covered, ERA5["large_scale_rain_rate"]] = 0.0005
    era5_merged[covered, ERA5["convective_rain_rate"]] = 0.0
    era5_merged[covered, ERA5["large_scale_snowfall_rate_water_equivalent"]] = 0.0
    era5_merged[covered, ERA5["convective_snowfall_rate_water_equivalent"]] = 0.0
    era5_merged[covered, ERA5["total_precipitation"]] = 0.0018
    era5_merged[covered, ERA5["precipitation_type"]] = 1.0
    era5_merged[covered, ERA5["prob"]] = 100.0

    gfs_merged = np.full((num_hours, max(GFS.values()) + 1), np.nan)
    gfs_merged[:, 0] = np.arange(num_hours) * 3600
    gfs_merged[:, GFS["temp"]] = 300.0
    gfs_merged[:, GFS["dew"]] = 285.0
    gfs_merged[:, GFS["pressure"]] = 102000.0
    gfs_merged[:, GFS["station_pressure"]] = 96000.0
    gfs_merged[:, GFS["cape"]] = 999.0
    gfs_merged[:, GFS["apparent"]] = 305.0
    gfs_merged[:, GFS["intensity"]] = 2.0 / 3600
    gfs_merged[:, GFS["rain"]] = 0.0
    gfs_merged[:, GFS["snow"]] = 1.0
    gfs_merged[:, GFS["ice"]] = 0.0
    gfs_merged[:, GFS["freezing_rain"]] = 0.0

    inputs = prepare_data_inputs(
        source_list=["era5", "gfs"],
        nbm_merged=None,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=None,
        gefs_merged=None,
        gfs_merged=gfs_merged,
        era5_merged=era5_merged,
        extra_vars=["stationPressure"],
        num_hours=num_hours,
        lat=40.0,
        lon=-75.0,
    )

    def chosen(name):
        # The hourly block takes the first non-NaN source each hour.
        stack = inputs[name]
        return np.choose(np.argmin(np.isnan(stack), axis=1), stack.T)

    def source_column(name):
        return np.argmin(np.isnan(inputs[name]), axis=1)

    era5_part, gfs_part = slice(0, era5_hours), slice(era5_hours, num_hours)
    for name, era5_value, gfs_value in [
        ("temperature_inputs", 290.0, 300.0),
        ("pressure_inputs", 101000.0, 102000.0),
        ("station_pressure_inputs", 95000.0, 96000.0),
        ("cape_inputs", 111.0, 999.0),
    ]:
        np.testing.assert_array_equal(chosen(name)[era5_part], era5_value, err_msg=name)
        np.testing.assert_array_equal(chosen(name)[gfs_part], gfs_value, err_msg=name)
    # Intensity and type come from the same source every hour (ERA5, then GFS).
    np.testing.assert_array_equal(
        source_column("prcipIntensity_inputs"), source_column("prcipType_inputs")
    )
    assert len(set(source_column("prcipIntensity_inputs")[era5_part])) == 1
    assert (
        source_column("prcipIntensity_inputs")[0]
        != source_column("prcipIntensity_inputs")[-1]
    )
    # Feels-like: GFS's apparent temperature only where ERA5 has no hour.
    assert np.isnan(chosen("feels_like_inputs")[era5_part]).all()
    np.testing.assert_array_equal(chosen("feels_like_inputs")[gfs_part], 305.0)


def test_prepare_data_inputs_includes_canadian_model_fields():
    """Canadian models must feed the hourly inputs with HRDPS ahead of GDPS and
    REPS ahead of GEPS, with their native units handled: cloud % -> fraction and
    the UV index used directly (no GFS-style flux scaling)."""
    num_hours = 3

    hrdps_merged = np.full((num_hours, max(HRDPS.values()) + 1), np.nan)
    hrdps_merged[:, HRDPS["temp"]] = 12.0
    hrdps_merged[:, HRDPS["dew"]] = 8.0
    hrdps_merged[:, HRDPS["rh"]] = 70.0
    hrdps_merged[:, HRDPS["wind"]] = 4.0
    hrdps_merged[:, HRDPS["wind_dir"]] = 90.0
    hrdps_merged[:, HRDPS["gust"]] = 5.0
    hrdps_merged[:, HRDPS["pressure"]] = 100000.0
    hrdps_merged[:, HRDPS["cloud"]] = 40.0
    hrdps_merged[:, HRDPS["uv"]] = 2.5
    hrdps_merged[:, HRDPS["solar"]] = 300.0
    hrdps_merged[:, HRDPS["cape"]] = 420.0
    hrdps_merged[:, HRDPS["intensity"]] = 1.0
    hrdps_merged[:, HRDPS["accum"]] = 3.0
    hrdps_merged[:, HRDPS["ptype"]] = 1.0

    gdps_merged = np.full((num_hours, max(GDPS.values()) + 1), np.nan)
    gdps_merged[:, GDPS["temp"]] = 11.0
    gdps_merged[:, GDPS["dew"]] = 7.0
    gdps_merged[:, GDPS["rh"]] = 68.0
    gdps_merged[:, GDPS["wind"]] = 3.5
    gdps_merged[:, GDPS["wind_dir"]] = 180.0
    gdps_merged[:, GDPS["gust"]] = 4.5
    gdps_merged[:, GDPS["station_pressure"]] = 101000.0
    gdps_merged[:, GDPS["cloud"]] = 50.0
    gdps_merged[:, GDPS["uv"]] = 1.5
    gdps_merged[:, GDPS["solar"]] = 280.0
    gdps_merged[:, GDPS["ozone"]] = 45.0
    gdps_merged[:, GDPS["cape"]] = 380.0
    gdps_merged[:, GDPS["intensity"]] = 0.8
    gdps_merged[:, GDPS["accum"]] = 2.5
    gdps_merged[:, GDPS["type"]] = 2.0

    geps_merged = np.full((num_hours, max(GEPS.values()) + 1), np.nan)
    geps_merged[:, GEPS["prob"]] = 0.65
    geps_merged[:, GEPS["accum"]] = 1.5
    geps_merged[:, GEPS["error"]] = 0.6
    geps_merged[:, GEPS["freezing_rain"]] = 0.2
    geps_merged[:, GEPS["ice"]] = 0.1
    geps_merged[:, GEPS["rain"]] = 0.6
    geps_merged[:, GEPS["snow"]] = 0.4

    reps_merged = np.full((num_hours, max(REPS.values()) + 1), np.nan)
    reps_merged[:, REPS["prob"]] = 0.70
    reps_merged[:, REPS["accum"]] = 1.8
    reps_merged[:, REPS["error"]] = 0.5
    reps_merged[:, REPS["freezing_rain"]] = 0.3
    reps_merged[:, REPS["ice"]] = 0.2
    reps_merged[:, REPS["rain"]] = 0.7
    reps_merged[:, REPS["snow"]] = 0.5

    inputs = prepare_data_inputs(
        source_list=["hrdps", "gdps", "geps", "reps"],
        nbm_merged=None,
        hrdps_merged=hrdps_merged,
        reps_merged=reps_merged,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=None,
        gdps_merged=gdps_merged,
        geps_merged=geps_merged,
        gefs_merged=None,
        gfs_merged=None,
        era5_merged=None,
        extra_vars=[],
        num_hours=num_hours,
        lat=45.0,
        lon=-75.0,
    )

    def first_choice(name):
        return inputs[name][:, 0]

    np.testing.assert_array_equal(first_choice("temperature_inputs"), 12.0)
    np.testing.assert_array_equal(first_choice("pressure_inputs"), 100000.0)
    np.testing.assert_array_equal(first_choice("wind_inputs"), 4.0)
    np.testing.assert_array_equal(first_choice("gust_inputs"), 5.0)
    np.testing.assert_allclose(first_choice("cloud_inputs"), 0.4)
    np.testing.assert_array_equal(first_choice("solar_inputs"), 300.0)
    np.testing.assert_array_equal(first_choice("cape_inputs"), 420.0)
    np.testing.assert_array_equal(first_choice("prcipProbability_inputs"), 0.70)
    np.testing.assert_array_equal(first_choice("accum_inputs"), 1.8)
    # REPS rain is the only component rate above the 0.5 threshold.
    np.testing.assert_array_equal(first_choice("prcipType_inputs"), PRECIP_IDX["rain"])
    np.testing.assert_array_equal(inputs["uv_inputs"], [[2.5, 1.5]] * num_hours)


@pytest.mark.parametrize(
    ("lat", "lon", "expected_source"),
    [
        pytest.param(45.42, -75.70, "gdps", id="ottawa_canadian_first"),
        pytest.param(39.74, -104.99, "gfs", id="denver_gfs_first"),
    ],
)
def test_thunderstorm_indices_use_regional_source_priority(lat, lon, expected_source):
    """The thunderstorm indices must follow the usual regional priority: the
    Canadian models first in Canada, GFS ahead of GDPS elsewhere. Wiring a source
    under the wrong key, or stacking in a fixed order, silently serves another
    model's (differently defined) lifted index, omega or CIN to the thunderstorm
    score."""
    num_hours = 2
    values = {
        "gdps": {"lifted_index": -5.0, "vertical_velocity": -0.4, "cin": -150.0},
        "gfs": {"lifted_index": -2.0, "vertical_velocity": -0.1, "cin": -30.0},
    }
    gdps_merged = np.full((num_hours, max(GDPS.values()) + 1), np.nan)
    gfs_merged = np.full((num_hours, max(GFS.values()) + 1), np.nan)
    for field in ("lifted_index", "vertical_velocity", "cin"):
        gdps_merged[:, GDPS[field]] = values["gdps"][field]
        gfs_merged[:, GFS[field]] = values["gfs"][field]

    inputs = prepare_data_inputs(
        source_list=["gdps", "gfs"],
        nbm_merged=None,
        hrdps_merged=None,
        reps_merged=None,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=None,
        gdps_merged=gdps_merged,
        geps_merged=None,
        gefs_merged=None,
        gfs_merged=gfs_merged,
        era5_merged=None,
        extra_vars=[],
        num_hours=num_hours,
        lat=lat,
        lon=lon,
    )

    expected = values[expected_source]
    for input_name, field in (
        ("lifted_index_inputs", "lifted_index"),
        ("vertical_velocity_inputs", "vertical_velocity"),
        ("convective_inhibition_inputs", "cin"),
    ):
        np.testing.assert_array_equal(inputs[input_name][:, 0], expected[field])


@pytest.mark.parametrize(
    ("argument", "model_idx"),
    [
        pytest.param("dataOut_urma", URMA, id="urma"),
        pytest.param("dataOut_rtma", RTMA, id="rtma"),
        pytest.param("dataOut_hrdps", HRDPS, id="hrdps"),
        pytest.param("dataOut_gdps", GDPS, id="gdps"),
    ],
)
def test_convert_data_to_celsius_converts_model(argument, model_idx):
    """Models ingested in Kelvin must be converted before use; a model missing
    from the conversion list would report temperatures near 290 °C."""
    data = np.full((2, max(model_idx.values()) + 1), np.nan)
    data[:, model_idx["temp"]] = 288.15
    data[:, model_idx["dew"]] = 283.15
    model_arrays = dict.fromkeys(
        (
            "dataOut",
            "dataOut_h2",
            "dataOut_hrrrh",
            "dataOut_nbm",
            "dataOut_gfs",
            "dataOut_ecmwf",
            "dataOut_rtma_ru",
            "era5_merged",
            "dataOut_dwd_mosmix",
            "dataOut_aigfs",
            "dataOut_aifs",
            "dataOut_hrdps",
            "dataOut_gdps",
        )
    )
    model_arrays[argument] = data

    convert_data_to_celsius(**model_arrays)

    np.testing.assert_allclose(data[:, model_idx["temp"]], 15.0)
    np.testing.assert_allclose(data[:, model_idx["dew"]], 10.0)


def test_hourly_humidity_uses_ecmwf_ahead_of_gfs():
    """The IFS store has a humidity column, but the hourly stack left ECMWF out, so
    hourly humidity came from GFS beside an ECMWF temperature and dew point. It must
    take ECMWF's place in the usual order, in percent like the other sources.
    """
    num_hours = 3
    ecmwf_merged = np.zeros((num_hours, max(ECMWF.values()) + 1))
    ecmwf_merged[:, ECMWF["humidity"]] = 61.0
    gfs_merged = np.zeros((num_hours, max(GFS.values()) + 1))
    gfs_merged[:, GFS["humidity"]] = 42.0

    inputs = prepare_data_inputs(
        source_list=["ecmwf_ifs", "gfs"],
        nbm_merged=None,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=ecmwf_merged,
        gefs_merged=None,
        gfs_merged=gfs_merged,
        era5_merged=None,
        extra_vars=[],
        num_hours=num_hours,
        lat=-33.9,
        lon=151.2,
    )

    assert inputs["humidity_inputs"][:, 0].tolist() == [61.0] * num_hours
    assert 42.0 in inputs["humidity_inputs"][0]


def test_trace_precipitation_does_not_reduce_estimated_visibility():
    """Regression: the Gültepe light-rain fit jumps from 874 km at 0 mm/h to
    46 km at 1e-6 mm/h, so a trace rate (common in ERA5 and CFS ensemble-mean
    rates) cut estimated visibility by a third in clear air. Rates below the
    precipitation noise threshold must estimate the same as a dry hour, while
    measurable rain still lowers it.
    """
    from API.api_utils import estimate_visibility_from_rh_pr

    dry, trace, light_rain = estimate_visibility_from_rh_pr(
        np.full(3, 70.0), np.array([0.0, 1e-4, 0.5])
    )
    assert trace == dry
    assert light_rain < dry


def test_cfs_precipitation_is_typed_and_sees_snow_by_wet_bulb():
    """CFS has no precipitation type, so its hours are typed by 2 m wet-bulb.
    At +2 C in dry air (50% RH) the wet-bulb is near -2 C and the precipitation
    falls as snow, though air temperature alone (the generic fallback) calls it
    rain. Snow also has to reach the visibility estimate: at the same humidity
    and liquid rate snow cuts visibility far more than rain, and treating it as
    rain left snowy CFS days reading clear. An hour without a wet-bulb
    (humidity missing) stays "none" for the hourly block's air-temperature
    fallback: called rain at -2 C, it would be turned into freezing rain.
    """
    from API.constants.model_const import CFS
    from tests.helpers.model_arrays import hourly_inputs, model_array

    cfs = model_array(CFS, 5, intensity=1.0)
    cfs[:, CFS["temp"]] = [2.0, 4.0, -2.0, 2.0, -2.0]
    cfs[:, CFS["humidity"]] = [50.0, 85.0, 85.0, 50.0, np.nan]
    cfs[3, CFS["intensity"]] = 0.0
    inputs = hourly_inputs(lat=45.0, lon=-75.0, source_list=["cfs"], cfs=cfs)

    np.testing.assert_array_equal(
        inputs["prcipType_inputs"][:, -1],
        [
            PRECIP_IDX["snow"],
            PRECIP_IDX["rain"],
            PRECIP_IDX["snow"],
            PRECIP_IDX["none"],
            PRECIP_IDX["none"],
        ],
    )
    _, rain_vis, snow_vis, _, _ = inputs["vis_inputs"][:, -1]
    # 85% RH and 1 mm/h: about 4.6 km in rain, 0.9 km in snow
    assert snow_vis < rain_vis / 3


def test_era5_visibility_estimate_clears_humid_air_in_wind():
    """The ERA5 visibility estimate read humidity alone, so a 96% RH hour was
    "Misty" (2.9 km) even in a strong wind, which mixes mist out. Wind must
    raise it well clear of mist, while calm humid air keeps the low estimate.
    """
    from API.api_utils import estimate_visibility_gultepe_rh_pr_numpy

    era5_rows = np.full((2, max(ERA5.values()) + 1), np.nan)
    era5_rows[:, ERA5["2m_temperature"]] = 8.1  # C, converted by the API
    era5_rows[:, ERA5["2m_dewpoint_temperature"]] = 7.5  # about 96% RH
    era5_rows[:, ERA5["large_scale_rain_rate"]] = 0.0
    era5_rows[:, ERA5["convective_rain_rate"]] = 0.0
    era5_rows[:, ERA5["10m_u_component_of_wind"]] = [0.0, 6.0]
    era5_rows[:, ERA5["10m_v_component_of_wind"]] = [0.0, 6.0]

    calm, windy = estimate_visibility_gultepe_rh_pr_numpy(
        era5_rows, var_index=ERA5, var_axis=1
    )
    assert calm < 5000  # mist
    assert windy > 15000


def test_cfs_uv_index_follows_the_sun_and_cloud():
    """CFS has no UV field, so its UV index is estimated from the sun's height
    and cloud cover. The sun-position arithmetic is easy to get subtly wrong
    (hour angle, longitudes given as 0-360, the equation of time), which would
    put the UV peak at the wrong hour; it must match astral, which the API
    already uses for sunrise and sunset. A clear Sydney summer noon must give
    a high UV index, the night none, and overcast skies much less.
    """
    import datetime

    from astral import Observer
    from astral.sun import elevation

    from API.api_utils import cos_solar_zenith, estimate_cfs_uv_index

    for lat, lon, when in (
        (51.5, -0.1, "2027-01-15T12:00"),
        (-33.9, 151.2, "2026-12-21T02:00"),
        (40.7, 286.0, "2027-07-04T17:00"),  # longitude as 0-360
        (64.8, -147.7, "2027-12-21T21:00"),
    ):
        moment = datetime.datetime.fromisoformat(when).replace(tzinfo=datetime.UTC)
        expected = elevation(
            Observer(lat, (lon + 180) % 360 - 180), moment, with_refraction=False
        )
        sun_height = np.degrees(
            np.arcsin(cos_solar_zenith(lat, lon, moment.timestamp()))
        )
        assert abs(sun_height - expected) < 0.2

    # Sydney, 21 December 2026: local noon (02 UTC) and midnight (14 UTC)
    noon, midnight = 1797818400.0, 1797861600.0
    clear_noon, clear_midnight, overcast_noon = estimate_cfs_uv_index(
        -33.9, 151.2, [noon, midnight, noon], [0.0, 0.0, 1.0]
    )
    assert 11 < clear_noon < 13
    assert clear_midnight == 0
    assert overcast_noon < clear_noon / 2
