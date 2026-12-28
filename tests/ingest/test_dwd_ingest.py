"""DWD MOSMIX ingest gap-filling tests."""

import json
import pickle
import zipfile

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from API.ingest_utils import (
    interpolate_temporal_gaps_efficiently,
    open_remote,
    read_published_run_time,
)
from ingest import DWD_Mosmix_Local_Ingest as dwd_ingest
from ingest.DWD_Mosmix_Local_Ingest import fill_station_gaps


def _station_frame(station_ids, n_times, **columns):
    times = pd.date_range("2026-01-01", periods=n_times, freq="1h")
    n_rows = len(station_ids) * n_times
    return pd.DataFrame(
        {
            "station_id": [sid for sid in station_ids for _ in range(n_times)],
            "time": list(times) * len(station_ids),
            "latitude": [50.0] * n_rows,
            "longitude": [10.0] * n_rows,
            "altitude": [100.0] * n_rows,
            **columns,
        }
    )


def test_long_station_gap_is_nulled_and_short_gaps_are_interpolated():
    """A station/variable with a gap longer than max_gap_hours must become all
    NaN so the API falls back to GFS/ECMWF instead of interpolating across a
    long DWD outage; short gaps must still be linearly interpolated.
    """
    nan = np.nan
    df = _station_frame(
        ["A", "B"],
        8,
        TMP_2maboveground=[1.0, 2.0, nan, nan, nan, nan, 7.0, 8.0]
        + [1.0, 2.0, nan, 4.0, 5.0, 6.0, 7.0, 8.0],
        VIS_surface=[10.0, 11.0, nan, nan, 14.0, 15.0, 16.0, 17.0]
        + [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0],
    )

    result = fill_station_gaps(df, max_gap_hours=3)

    station_a = result[result["station_id"] == "A"]
    station_b = result[result["station_id"] == "B"]
    # Station A: 4-hour temperature gap > 3 -> whole series dropped.
    assert station_a["TMP_2maboveground"].isna().all()
    # Station A: 2-hour visibility gap is interpolated; other variables unaffected.
    np.testing.assert_allclose(
        station_a["VIS_surface"].to_numpy(), np.arange(10.0, 18.0)
    )
    np.testing.assert_allclose(
        station_b["TMP_2maboveground"].to_numpy(), np.arange(1.0, 9.0)
    )


def test_precip_and_ptype_fill_short_gaps_and_leave_long_gaps_missing():
    """A long gap is genuinely missing data. Precipitation was zero-filled across it,
    publishing "no rain" with no forecast behind it, and the type code was carried
    across it (ww ends 70 hours early at many stations). Those hours must stay
    missing so another model fills them, while the rest of the station's series stays
    usable and DWD's routine short gaps in RR1c are still filled.
    """
    nan = np.nan
    df = _station_frame(
        ["A"],
        12,
        APCP_surface=[0.0, nan, nan, 3.0, 2.0, nan, nan, nan, nan, 1.0, 1.0, 1.0],
        PTYPE_surface=[1.0, nan, nan, 2.0, 2.0, 2.0, 2.0, 2.0, nan, nan, nan, nan],
    )

    result = fill_station_gaps(df, max_gap_hours=3)

    np.testing.assert_allclose(
        result["APCP_surface"].to_numpy(),
        [0.0, 1.0, 2.0, 3.0, 2.0, nan, nan, nan, nan, 1.0, 1.0, 1.0],
    )
    np.testing.assert_allclose(
        result["PTYPE_surface"].to_numpy(),
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, nan, nan, nan, nan],
    )


def test_gridded_temporal_gap_fill_uses_nearest_for_ptype():
    """After gridding, DWD fills time gaps with interpolate_temporal_gaps_efficiently.
    Continuous fields are interpolated linearly and edges extended, but the
    categorical precipitation type must use nearest-neighbour so codes are never
    averaged into a different (invalid) type (#463).
    """
    nan = np.nan
    values = np.array([nan, 0.0, nan, nan, 3.0, nan]).reshape(6, 1, 1)

    def _var():
        return xr.DataArray(
            da.from_array(values, chunks=values.shape),
            dims=("time", "y", "x"),
            coords={"time": np.arange(6)},
        )

    ds = xr.Dataset({"TMP_2maboveground": _var(), "PTYPE_surface": _var()})

    result = interpolate_temporal_gaps_efficiently(
        ds, nearest_vars=["PTYPE_surface"], max_gap_hours=3, time_dim="time"
    ).compute()

    np.testing.assert_allclose(
        result["TMP_2maboveground"].values.ravel(), [0.0, 0.0, 1.0, 2.0, 3.0, 3.0]
    )
    np.testing.assert_allclose(
        result["PTYPE_surface"].values.ravel(), [0.0, 0.0, 0.0, 3.0, 3.0, 3.0]
    )


@pytest.mark.parametrize(
    "times",
    [
        pytest.param(np.arange(9), id="numeric-time"),
        pytest.param(
            np.datetime64("2026-11-04T00") + np.arange(9) * np.timedelta64(1, "h"),
            id="datetime-time",
        ),
    ],
)
def test_gridded_gap_fill_leaves_long_gaps_missing(times):
    """Long gaps are genuinely missing. [1, nan x 5, 7] became [1, 2, 3, 4, 4, 4, 7]
    with a 3 hour limit: a partial ramp, a flat line and a jump. A gap past the limit
    must stay missing, in the series or at its ends, so another model can fill those
    hours, and a gap at the limit is still filled. The real store has datetimes, where
    the limit is a duration.
    """

    def _gridded(values):
        values = np.array(values).reshape(9, 1, 1)
        return xr.Dataset(
            {
                "TMP_2maboveground": xr.DataArray(
                    da.from_array(values, chunks=values.shape),
                    dims=("time", "y", "x"),
                    coords={"time": times},
                )
            }
        )

    def _filled(values):
        return (
            interpolate_temporal_gaps_efficiently(
                _gridded(values), max_gap_hours=3, time_dim="time"
            )
            .compute()["TMP_2maboveground"]
            .values.ravel()
        )

    nan = np.nan
    np.testing.assert_allclose(
        _filled([nan, 1.0, nan, nan, nan, nan, nan, 7.0, nan]),
        [1.0, 1.0, nan, nan, nan, nan, nan, 7.0, 7.0],
    )
    np.testing.assert_allclose(
        _filled([nan, 1.0, nan, nan, nan, 5.0, nan, 7.0, nan]),
        [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0],
    )
    # Long ends stay missing too, with short ones still extended
    np.testing.assert_allclose(
        _filled([nan, nan, nan, nan, 5.0, 5.0, 5.0, nan, nan]),
        [nan, nan, nan, nan, 5.0, 5.0, 5.0, 5.0, 5.0],
    )
    np.testing.assert_allclose(
        _filled([nan, 5.0, 5.0, 5.0, nan, nan, nan, nan, nan]),
        [5.0, 5.0, 5.0, 5.0, nan, nan, nan, nan, nan],
    )


def _write_mosmix_kmz(path, points, no_forecast=None):
    """A MOSMIX-S KMZ of three hours, with one station per ``points`` entry. The one
    numbered ``no_forecast`` only has a parameter the ingest doesn't use."""
    elements = ("TTT", "Td", "PPPP", "FF", "DD", "FX1", "RR1c", "N", "VV", "ww")
    forecast = "".join(
        f'<dwd:Forecast dwd:elementName="{name}"><dwd:value>280 280 280</dwd:value>'
        "</dwd:Forecast>"
        for name in (*elements, "Rad1h")
    )
    no_values = (
        forecast.replace("280 280 280", "- - -")
        + '<dwd:Forecast dwd:elementName="SunD1"><dwd:value>0 0 0</dwd:value>'
        "</dwd:Forecast>"
    )
    steps = "".join(
        f"<dwd:TimeStep>2026-12-28T0{hour}:00:00.000Z</dwd:TimeStep>"
        for hour in (1, 2, 3)
    )
    stations = "".join(
        f"<kml:Placemark><kml:name>{number:05d}</kml:name>"
        f"<kml:description>STATION {number}</kml:description>"
        f"<kml:ExtendedData>{no_values if number == no_forecast else forecast}"
        f"</kml:ExtendedData>{point}</kml:Placemark>"
        for number, point in enumerate(points)
    )
    with zipfile.ZipFile(path, "w") as kmz:
        kmz.writestr(
            "MOSMIX_S.kml",
            '<kml:kml xmlns:kml="http://www.opengis.net/kml/2.2" xmlns:dwd='
            '"https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">'
            "<kml:Document><kml:ExtendedData><dwd:ProductDefinition>"
            "<dwd:IssueTime>2026-12-28T00:00:00.000Z</dwd:IssueTime>"
            f"<dwd:ForecastTimeSteps>{steps}</dwd:ForecastTimeSteps>"
            f"</dwd:ProductDefinition></kml:ExtendedData>{stations}"
            "</kml:Document></kml:kml>",
        )


def test_unusable_stations_neither_stop_the_ingest_nor_hide_a_neighbour(
    tmp_path, monkeypatch
):
    """One station without usable coordinates failed the whole MOSMIX run, so every
    other station went stale with it. It must be left out and the rest published. One
    without a forecast (31 of 5,648 on 2026-12-28) won the grid cells it was nearest
    to, so the API had no MOSMIX data there although a neighbour did. A
    file that lost many of its stations must still fail, with nothing published.
    """
    no_position = [
        "",
        "<kml:Point></kml:Point>",
        "<kml:Point><kml:coordinates>10.0</kml:coordinates></kml:Point>",
        "<kml:Point><kml:coordinates>-,-,-</kml:coordinates></kml:Point>",
    ]
    points = no_position + [
        f"<kml:Point><kml:coordinates>{lon}.0,50.0,100.0</kml:coordinates></kml:Point>"
        for lon in range(46)
    ]
    # A station without a forecast right on a grid cell, and a good one 7 km away
    no_forecast = len(points)
    points += [
        f"<kml:Point><kml:coordinates>{lon},50.0,100.0</kml:coordinates></kml:Point>"
        for lon in (60.0, 60.1)
    ]
    process_dir = tmp_path / "process"
    process_dir.mkdir()
    monkeypatch.setattr(dwd_ingest, "forecast_process_dir", str(process_dir))
    monkeypatch.setattr(
        dwd_ingest, "forecast_process_path", str(process_dir / "DWD_Process")
    )
    monkeypatch.setattr(dwd_ingest, "tmp_dir", str(process_dir / "Downloads"))
    monkeypatch.setattr(dwd_ingest, "save_type", "Download")

    def run_ingest(prod, points):
        monkeypatch.setattr(dwd_ingest, "forecast_path", str(prod))
        monkeypatch.setattr(
            dwd_ingest,
            "download_mosmix_file",
            lambda url, path: _write_mosmix_kmz(path, points, no_forecast),
        )
        dwd_ingest.main()

    run_ingest(tmp_path / "Prod", points)
    published = tmp_path / "Prod" / dwd_ingest.ingest_version
    remote = open_remote(str(published), "Download")
    run_time = read_published_run_time(remote, "DWD_MOSMIX.time.pickle")
    assert run_time == pd.Timestamp("2026-12-28", tz="UTC")
    station_map = pickle.loads((published / "DWD_MOSMIX_stations.pickle").read_bytes())
    mapped = {station["id"] for cell in station_map.values() for station in cell}
    good = set(range(4, len(points))) - {no_forecast}
    assert mapped == {f"{number:05d}" for number in good}
    pointer = json.loads((published / "DWD_MOSMIX.current.json").read_text())
    store = zarr.open_array(published / pointer["store"], mode="r")
    y = np.flatnonzero(dwd_ingest.GFS_GRID_LATS == 50.0)[0]
    x = np.flatnonzero(dwd_ingest.GFS_GRID_LONS == 60.0)[0]
    assert (store[0, :, y, x] == 280).all()
    assert station_map[(y, x)][0]["id"] == f"{no_forecast + 1:05d}"

    with pytest.raises(ValueError, match="Only 10 of 14 stations"):
        run_ingest(tmp_path / "Broken", points[:14])
    assert not list((tmp_path / "Broken").rglob("*.pickle"))
