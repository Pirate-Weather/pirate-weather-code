"""Regression tests for URMA and the hourly RTMA as recent Time Machine sources."""

import datetime
import logging

import numpy as np
import pytest
import tensorstore as ts

from API.constants.api_const import PRECIP_IDX
from API.constants.forecast_const import DATA_HOURLY
from API.constants.model_const import GEFS, GFS, RTMA, URMA
from API.current.metrics import (
    InterpolationState,
    _get_feels_like,
    _get_humidity,
    _get_pressure,
    _get_station_pressure,
    _get_temp,
    _urma_with_gfs_fallback,
    build_current_section,
)
from API.data_inputs import prepare_data_inputs
from API.forecast_sources import (
    USED_SOURCE_KEYS,
    SourceMetadata,
    _merge_urma_source,
    merge_hourly_models,
    select_used_sources,
)
from API.hourly.block import _calculate_derived_metrics, build_hourly_block
from API.io.store_reader import ModelStore, WeatherParallel
from API.request.grid_indexing import ZarrSources, calculate_grid_indexing
from tests.helpers.hourly import hourly_block_kwargs
from tests.helpers.model_arrays import hourly_inputs, model_array


def _model_data(hours: int = 3) -> tuple[np.ndarray, np.ndarray]:
    urma = np.full((hours, max(URMA.values()) + 1), np.nan)
    gfs = np.full((hours, max(GFS.values()) + 1), np.nan)
    urma[:, URMA["temp"]] = 15
    urma[:, URMA["humidity"]] = 0.6
    urma[:, URMA["wind_u"]] = 3
    urma[:, URMA["wind_v"]] = 4
    urma[:, URMA["pressure"]] = 90000
    gfs[:, GFS["temp"]] = 10
    gfs[:, GFS["apparent"]] = 9
    gfs[:, GFS["humidity"]] = 40
    gfs[:, GFS["pressure"]] = 101000
    gfs[:, GFS["station_pressure"]] = 91000
    gfs[:, GFS["wind_u"]] = 6
    gfs[:, GFS["wind_v"]] = 8
    return urma, gfs


def _merge_kwargs(**overrides):
    """``merge_hourly_models`` arguments with every source missing."""
    sources = (
        *("hrrrh", "h2", "nbm", "gfs", "ecmwf", "gefs", "hrdps", "gdps", "geps"),
        *("reps", "dwd_mosmix", "aigfs", "aigefs", "aifs"),
    )
    return {
        **{f"data_{source}": None for source in sources},
        "logger": logging.getLogger(__name__),
        "loc_tag": "test",
        **overrides,
    }


def _current_section_kwargs(hour_times, request_time):
    """SI ``build_current_section`` arguments for a dry Time Machine minute."""
    unused = ("dataOut_rtma_ru", "hrrrSubHInterpolation", "HRRR_Merged", "NBM_Merged")
    unused += ("DWD_MOSMIX_Merged", "ECMWF_Merged", "ERA5_MERGED", "translation")
    units = ("prepAccumUnit", "prepIntensityUnit", "windUnit", "visUnits", "tempUnits")
    zeros = ("dayZeroRain", "dayZeroSnow", "dayZeroIce", "tz_offset", "ETOPO")
    intensities = ("minuteRainIntensity", "minuteSnowIntensity", "minuteSleetIntensity")
    minute = {
        "precipIntensity": 0,
        "precipProbability": 0,
        "precipIntensityError": 0,
        "precipType": "none",
    }
    return {
        **dict.fromkeys(unused),
        **dict.fromkeys(units, 1.0),
        **dict.fromkeys(zeros, 0.0),
        **dict.fromkeys(intensities, np.zeros(1)),
        "hour_array_grib": hour_times,
        "minute_array_grib": np.array([request_time]),
        "InterPminute": np.zeros((1, 10)),
        "minuteItems": [minute],
        "InterSday": np.zeros((1, 21)),
        "humidUnit": 0.01,
        "elevUnit": 1.0,
        "extraVars": [],
        "summaryText": False,
        "icon": "darksky",
        "unitSystem": "si",
        "version": 2,
        "timeMachine": True,
        "tmExtra": False,
        "lat": 40,
        "lon_IN": -105,
        "tz_name": "UTC",
        "logger": logging.getLogger(__name__),
        "loc_tag": "test",
    }


def test_urma_merge_aligns_by_timestamp_and_reports_only_contributing_data():
    """URMA analyses are irregular hourly observations: each must land on its own
    hour (within the tolerance), and URMA is listed in flags.sources with its
    latest contributing hour only when it supplied data for the request window.
    """
    base = datetime.datetime(2026, 9, 20, tzinfo=datetime.UTC).timestamp()
    raw, _ = _model_data(4)
    raw[:, 0] = [base - 3600, base + 60, base + 2 * 3600 + 64, base + 7 * 3600]
    raw[1, URMA["temp"]] = np.nan
    merged, latest = _merge_urma_source(raw, base, 4, base - 1)

    assert latest == base + 2 * 3600
    np.testing.assert_array_equal(merged[:, URMA["temp"]], [np.nan, np.nan, 15, np.nan])
    assert _merge_urma_source(raw, base, 4, base + 3 * 3600) == (None, None)

    raw, _ = _model_data(1)
    raw[0, 0] = base
    args = _merge_kwargs(
        metadata=SourceMetadata([], {}, {}),
        num_hours=2,
        base_day_utc_grib=base,
        data_urma=raw,
        urma_min_timestamp=base - 3600,
    )
    result = merge_hourly_models(**args)
    assert "urma" in result.metadata.source_list
    assert result.metadata.source_times["urma"] == "2026-09-20 00Z"

    args["metadata"] = SourceMetadata([], {}, {})
    args["urma_min_timestamp"] = base + 3600
    result = merge_hourly_models(**args)
    assert result.urma is None
    assert "urma" not in result.metadata.source_list


def test_hourly_inputs_prefer_urma_and_preserve_pressure_meaning():
    """URMA must lead hourly inputs with GFS filling gaps, and URMA surface
    pressure must feed stationPressure, never sea-level pressure.
    """
    urma, gfs = _model_data()
    urma[1, URMA["temp"]] = np.nan
    urma[2, URMA["pressure"]] = np.nan
    gfs[:, GFS["intensity"]] = 0.001
    inputs = prepare_data_inputs(
        source_list=["urma", "gfs"],
        nbm_merged=None,
        hrrr_merged=None,
        dwd_mosmix_merged=None,
        ecmwf_merged=None,
        gefs_merged=None,
        gfs_merged=gfs,
        era5_merged=None,
        extra_vars=["stationPressure"],
        num_hours=3,
        lat=40,
        lon=-105,
        urma_merged=urma,
    )

    np.testing.assert_array_equal(inputs["temperature_inputs"][:, 0], [15, np.nan, 15])
    np.testing.assert_array_equal(inputs["temperature_inputs"][:, 1], [10, 10, 10])
    np.testing.assert_array_equal(inputs["humidity_inputs"][:, 0], [60, 60, 60])
    np.testing.assert_array_equal(inputs["pressure_inputs"][:, 0], [101000] * 3)
    np.testing.assert_array_equal(
        inputs["station_pressure_inputs"][:, 0], [90000, 90000, np.nan]
    )
    np.testing.assert_array_equal(inputs["station_pressure_inputs"][:, 1], [91000] * 3)
    np.testing.assert_array_equal(inputs["prcipIntensity_inputs"][:, 0], [3.6] * 3)


def test_current_uses_urma_with_per_hour_gfs_fallback():
    """Currently interpolates between two hours; a missing URMA hour must fall
    back to GFS for that hour only, and feels-like uses the computed value only
    while URMA is the active current source (otherwise GFS apparent temperature).
    """
    urma, gfs = _model_data(2)
    urma[1, URMA["temp"]] = np.nan
    urma[1, URMA["humidity"]] = np.nan
    combined = _urma_with_gfs_fallback(urma, gfs)
    state = InterpolationState(idx1=0, idx2=1, fac1=0.5, fac2=0.5)
    model_data = {"URMA_Merged": combined, "GFS_Merged": gfs, "has_hrrr_merged": False}
    sources = ["urma", "gfs"]

    assert _get_temp(sources, model_data, state, 40, -105) == pytest.approx(12.5)
    assert _get_humidity(sources, model_data, state, 0.01, 40, -105) == pytest.approx(
        0.5
    )
    assert _get_pressure(sources, model_data, state, 40, -105) == 101000
    assert _get_station_pressure(sources, model_data, state) == 90000

    model_data["urma_active_current"] = True
    assert _get_feels_like(sources, model_data, state, True, 13) == 13
    model_data["urma_active_current"] = False
    assert _get_feels_like(sources, model_data, state, True, 13) == 9


def test_hourly_feels_like_uses_selected_conditions_on_urma_hours():
    """On URMA hours feels-like is recomputed from the observed conditions
    rather than taken from the model's own apparent temperature.
    """
    hourly = np.zeros((2, max(DATA_HOURLY.values()) + 1))
    hourly[:, DATA_HOURLY["temp"]] = 20
    hourly[:, DATA_HOURLY["humidity"]] = 0.5
    hourly[:, DATA_HOURLY["wind"]] = 2
    hourly[:, DATA_HOURLY["solar"]] = 100
    hourly[:, DATA_HOURLY["feels_like"]] = 25

    _calculate_derived_metrics(
        hourly, np.array([0, 0]), 0, True, urma_hour_mask=np.array([True, False])
    )

    assert hourly[0, DATA_HOURLY["feels_like"]] == pytest.approx(
        hourly[0, DATA_HOURLY["apparent"]]
    )
    assert hourly[1, DATA_HOURLY["feels_like"]] == 25


def test_time_machine_hours_go_from_urma_to_rtma_to_gfs():
    """NOAA posts each URMA hour about 7 hours late, so the newest hours of a US
    Time Machine day come from the hourly RTMA, then GFS (#883). Losing the per-hour
    and per-field order puts forecast values next to analysed ones (a 2 C step on
    the day it was measured), and a precipitation type stack that no longer lines up
    with the intensity stack types an hour by another model.
    """
    num_hours = 8
    base = datetime.datetime(2026, 12, 24, tzinfo=datetime.UTC).timestamp()

    def raw(index_map, hours, **columns):
        data = model_array(index_map, len(hours), **columns)
        data[:, 0] = base + 3600 * np.asarray(hours)
        return data

    analysis = {"humidity": 0.8, "wind_u": 3, "wind_v": 4}
    # Cold enough for snow at hours 2 and 5, warm elsewhere.
    # URMA has hours 0-3, without hour 2's gust
    urma = raw(URMA, range(4), dew=5, gust=11, pressure=90000, **analysis)
    urma[:, URMA["temp"]] = [10, 11, 0, 13]
    urma[2, URMA["dew"]] = -1
    urma[2, URMA["gust"]] = np.nan
    # RTMA has hours 1-6; hour 4 has no precipitation analysis, hour 6 nothing else
    rtma = raw(RTMA, range(1, 7), dew=5, gust=22, pressure=90500, **analysis)
    rtma[:, RTMA["temp"]] = [21, 22, 23, 24, -0.5, np.nan]
    rtma[4, RTMA["dew"]] = -2
    rtma[5, 1:] = np.nan
    rtma[:, RTMA["accum"]] = [0, 1.5, 2, np.nan, 0.8, 1.2]
    # GFS has every hour: 3.6 mm/h of rain, snow at hour 3, where it is 13 C, and hour
    # 6, freezing rain at hour 5, dry at hour 2
    gfs = raw(
        GFS,
        range(num_hours),
        temp=30,
        dew=5,
        apparent=9,
        humidity=40,
        wind_u=6,
        wind_v=8,
        gust=33,
        pressure=101000,
        station_pressure=91000,
        intensity=0.001,
        accum=3.6,
        snow=0,
        ice=0,
        freezing_rain=0,
        rain=1,
    )
    for hour in (3, 6):
        gfs[hour, [GFS["rain"], GFS["snow"]]] = [0, 1]
    gfs[5, [GFS["rain"], GFS["freezing_rain"]]] = [0, 1]
    gfs[2, [GFS["rain"], GFS["intensity"], GFS["accum"]]] = 0
    # GEFS leads GFS's type with snow, and gives hours 2 and 3, wet in RTMA, no
    # chance of precipitation
    gefs = model_array(GEFS, num_hours, snow=1, ice=0, freezing_rain=0, rain=0)
    gefs[2:4, GEFS["prob"]] = 0

    def merge(data_urma):
        return merge_hourly_models(
            **_merge_kwargs(
                metadata=SourceMetadata(["gfs"], {"gfs": "2026-12-24 00Z"}, {}),
                num_hours=num_hours,
                base_day_utc_grib=base,
                data_gfs=gfs,
                data_urma=data_urma,
                data_rtma=rtma,
                urma_min_timestamp=base - 86400,
            )
        )

    def build(merged, source_list):
        hourly = np.zeros((num_hours, max(DATA_HOURLY.values()) + 1))
        used_hours = np.zeros((num_hours, len(USED_SOURCE_KEYS)), dtype=bool)
        inputs = hourly_inputs(
            lat=40,
            lon=-105,
            source_list=source_list,
            extra_vars=["stationPressure"],
            gefs=gefs,
            gfs=merged.gfs if "gfs" in source_list else None,
            urma=merged.urma,
            rtma=merged.rtma,
        )
        build_hourly_block(
            **hourly_block_kwargs(
                num_hours,
                InterPhour=hourly,
                timeMachine=True,
                humidUnit=0.01,
                extraVars=["stationPressure"],
                urma_hour_mask=np.isfinite(merged.urma[:, URMA["temp"]]),
                used_hours=used_hours,
                **inputs,
            )
        )
        return hourly, used_hours

    result = merge(urma)
    hourly, used_hours = build(result, [*result.metadata.source_list, "gefs"])

    def column(name):
        return hourly[:, DATA_HOURLY[name]]

    np.testing.assert_array_equal(column("temp"), [10, 11, 0, 13, 24, -0.5, 30, 30])
    np.testing.assert_array_equal(column("gust"), [11, 11, 22, 11, 22, 22, 33, 33])
    np.testing.assert_array_equal(column("pressure"), [101000] * num_hours)
    np.testing.assert_array_equal(
        column("station_pressure"), [90000] * 4 + [90500] * 2 + [91000] * 2
    )
    np.testing.assert_array_equal(column("feels_like")[:6], column("apparent")[:6])
    np.testing.assert_array_equal(column("feels_like")[6:], [9, 9])

    # RTMA's precipitation wherever it has any, over URMA's hours too, a dry hour
    # included; GFS at hour 4
    amounts = [3.6, 0, 1.5, 2, 3.6, 0.8, 1.2, 3.6]
    np.testing.assert_allclose(column("accum"), amounts)
    np.testing.assert_allclose(column("intensity"), amounts)
    # RTMA's wet hours take GFS's type, not that of GEFS, which leads the stack. Hour
    # 2, dry in GFS, is snow by the analysed wet bulb, and hour 3 rain, too warm for
    # GFS's snow. Hour 6 keeps it, with no analysed temperature to say otherwise
    none, rain, snow, ice = (
        PRECIP_IDX[name] for name in ("none", "rain", "snow", "ice")
    )
    np.testing.assert_array_equal(
        column("type"), [rain, none, snow, rain, rain, ice, snow, rain]
    )
    # The hours at 0 % still count, with one type for amount and intensity
    np.testing.assert_allclose(column("rain"), [3.6, 0, 0, 2, 3.6, 0, 0, 3.6])
    np.testing.assert_allclose(column("rain_intensity"), column("rain"))
    assert column("snow")[2] > 0
    np.testing.assert_allclose(column("snow_intensity")[2], 15)
    np.testing.assert_allclose(column("ice")[5], 0.8)

    # exclude=gfs: every wet RTMA hour is typed by the analysed wet bulb
    without_gfs, _ = build(result, ["urma", "rtma", "gefs"])
    np.testing.assert_array_equal(
        without_gfs[[1, 2, 3, 5], DATA_HOURLY["type"]], [none, snow, rain, snow]
    )
    np.testing.assert_allclose(without_gfs[[3, 5], DATA_HOURLY["rain"]], [2, 0])

    # Currently at 03:30, between a URMA hour and an RTMA hour
    state = InterpolationState(idx1=3, idx2=4, fac1=0.5, fac2=0.5)
    model_data = {"URMA_Merged": _urma_with_gfs_fallback(result.urma, result.gfs)}
    assert _get_temp(["urma"], model_data, state, 40, -105) == pytest.approx(18.5)

    def used(merged, *, hourly_used=used_hours, **options):
        kwargs = {
            "minutely_used": set(),
            "current_used": {"urma"},
            "daily_used": set(),
            "ai_blends": {"urma": merged.urma_blend},
            "ex_currently": False,
            "ex_minutely": True,
            "ex_hourly": False,
            "ex_daily": False,
            "day_night": False,
            "time_machine": True,
            "base_time_offset": 0,
            "current_rows": [3, 4],
            "output_hours": 24,
            "rrfs_grid": None,
        }
        return select_used_sources(
            merged.metadata, hourly_used, **{**kwargs, **options}
        )

    assert used(result) == ["gfs", "urma", "rtma"]
    assert result.metadata.used_source_times == {
        "gfs": "2026-12-24 00Z",
        "urma": "2026-12-24 03Z",
        "rtma": "2026-12-24 06Z",
    }

    # Currently alone is credited to the hours it was interpolated from: one within
    # 2 minutes of a full hour (URMA's last at 03:00, RTMA's first at 04:00), else both
    def current_sources(hour):
        current_used = set()
        section = build_current_section(
            **_current_section_kwargs(
                base + 3600 * np.arange(num_hours), base + 3600 * hour
            ),
            sourceList=result.metadata.source_list,
            GFS_Merged=result.gfs,
            URMA_Merged=result.urma,
            used_sources=current_used,
        )
        return used(
            result,
            ex_hourly=True,
            ex_daily=True,
            current_used=current_used,
            current_rows=section.hour_rows,
        )

    assert current_sources(3) == ["gfs", "urma"]
    assert current_sources(3.5) == ["gfs", "urma", "rtma"]
    assert current_sources(4 - 1 / 60) == ["gfs", "rtma"]
    assert current_sources(4) == ["gfs", "rtma"]

    # No URMA hour yet: RTMA serves alone, and URMA is not reported
    rtma_only = merge(None)
    np.testing.assert_array_equal(
        rtma_only.urma[:, URMA["temp"]],
        [np.nan, 21, 22, 23, 24, -0.5, np.nan, np.nan],
    )
    assert "urma" not in rtma_only.metadata.source_times
    assert used(rtma_only) == ["gfs", "rtma"]


class _Weather:
    def __init__(self, data):
        self.data = data
        self.calls = []

    async def zarr_read(self, model, opened_zarr, x, y):
        self.calls.append((model, x, y))
        return self.data


@pytest.mark.asyncio
async def test_urma_reader_keeps_missing_observations_for_gfs_fallback():
    """The reader must keep gaps as NaN for every model, so the merge takes
    another model for those hours instead of interpolating values the source
    never gave (URMA observations, GDPS CAPE where no parcel is buoyant).
    """
    # Stores hold no time column: the variable in API column c is store index c - 1
    values = np.ones((max(URMA.values()), 3, 1, 1))
    values[URMA["temp"] - 1, 1, 0, 0] = np.nan
    store = ModelStore(
        array=ts.array(values), times=1.79e9 + 3600 * np.arange(3), version="test"
    )
    weather = WeatherParallel()

    urma = await weather.zarr_read("URMA", store, 0, 0)
    assert np.isnan(urma[1, URMA["temp"]])

    gfs = await weather.zarr_read("GFS", store, 0, 0)
    assert np.isnan(gfs[1, URMA["temp"]])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lat", "lon", "time_machine", "excluded", "age_days", "read"),
    [
        pytest.param(40, -105, True, "", 1, {"URMA", "RTMA"}, id="recent-timemachine"),
        pytest.param(40, -105, True, "urma", 1, {"RTMA"}, id="urma-excluded"),
        pytest.param(40, -105, True, "rtma", 1, {"URMA"}, id="rtma-excluded"),
        # The requested day ends before the first of RTMA's 48 hours
        pytest.param(40, -105, True, "", 4, {"URMA"}, id="older-than-rtma"),
        pytest.param(40, -105, False, "", 1, set(), id="forecast-request"),
        pytest.param(0, 0, True, "", 1, set(), id="outside-domain"),
        # Where the grid's projection divides by zero
        pytest.param(-90, 0, True, "", 1, set(), id="south-pole"),
        pytest.param(40, -105, True, "", 20, set(), id="too-old"),
        pytest.param(40, -105, True, "", -2, set(), id="future"),
    ],
)
async def test_urma_and_rtma_reads_require_recent_history_inside_domain(
    lat, lon, time_machine, excluded, age_days, read, monkeypatch
):
    """URMA and the hourly RTMA are only read for recent Time Machine requests inside
    their domain, and each only when not itself excluded; reading them elsewhere
    (above all in forecast requests) wastes I/O or serves no data.
    """
    monkeypatch.setattr(
        "API.request.grid_indexing._load_era5_slice", lambda *args, **kwargs: False
    )
    now = datetime.datetime(2026, 9, 21)
    raw, _ = _model_data(1)
    raw[0, 0] = (
        (now - datetime.timedelta(days=1)).replace(tzinfo=datetime.UTC).timestamp()
    )
    weather = _Weather(raw)
    sources = ZarrSources(
        subh=None,
        hrrr_6h=None,
        hrrr=None,
        nbm=None,
        gfs=None,
        ecmwf=None,
        gefs=None,
        urma=object(),
        rtma=ModelStore(
            array=None,
            times=now.replace(tzinfo=datetime.UTC).timestamp()
            - 3600 * np.arange(48, 0, -1),
            version="test",
        ),
    )
    result = await calculate_grid_indexing(
        lat=lat,
        lon=lon % 360,
        az_lon=lon,
        utc_time=now - datetime.timedelta(days=age_days),
        now_time=now,
        time_machine=time_machine,
        ex_hrrr=1,
        ex_nbm=1,
        ex_gfs=1,
        ex_urma=int(excluded == "urma"),
        ex_rtma=int(excluded == "rtma"),
        ex_ecmwf=1,
        ex_gefs=1,
        ex_rtma_ru=1,
        ex_dwd_mosmix=1,
        ex_aigfs=1,
        ex_aigefs=1,
        ex_aifs=1,
        read_wmo_alerts=False,
        base_day_utc=now - datetime.timedelta(days=age_days),
        num_hours=24,
        zarr_sources=sources,
        weather=weather,
        logger=logging.getLogger(__name__),
    )
    assert {model for model, _, _ in weather.calls} == read
    assert isinstance(result.dataOut_urma, np.ndarray) is ("URMA" in read)
    assert isinstance(result.dataOut_rtma, np.ndarray) is ("RTMA" in read)
