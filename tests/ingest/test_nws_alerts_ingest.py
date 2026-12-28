"""NWS alert ingest: active-alert merge, duplicate handling and grid output."""

import datetime
import io
import json
import logging
import tarfile

import geopandas as gp
import numpy as np
import pytest
import zarr
from shapely.geometry import box

from API import alerts
from ingest import NWS_Alerts_Local as nws

# Modelled on the 2026-10-22 Peachtree City SPS (issue 698): the original, a
# RESENT copy with the same issuance time, and a correction 26 minutes later
# that references the original. All three were active at once.
ORIGINAL_ID = "urn:oid:2.49.0.1.840.0.original.001.1"
RESENT_ID = "urn:oid:2.49.0.1.840.0.resent.001.1"
CORRECTION_ID = "urn:oid:2.49.0.1.840.0.correction.001.1"
EXPIRATION = "2026-10-22T13:15:00-04:00"
ORIGINAL_SENT = "2026-10-22T01:02:00-04:00"
CORRECTION_EFFECTIVE = "2026-10-22T01:28:00-04:00"

# A 2x2 grid: ZONE covers only cell [0, 0] (34.1, -84.5), OTHER_ZONE only
# cell [1, 1] (35.0, -84.0).
GRID_LONS = np.array([-84.5, -84.0])
GRID_LATS = np.array([34.1, 35.0])
ZONE = box(-84.7, 34.0, -84.3, 34.3)
OTHER_ZONE = box(-84.2, 34.8, -83.8, 35.2)


def _active_alert(cap_id, sent, references, message_type="Alert"):
    """One JSON-LD record from api.weather.gov/alerts/active."""
    return {
        "id": cap_id,
        "geometry": None,
        "headline": "Special Weather Statement issued October 22",
        "event": "Special Weather Statement",
        "description": "Relative humidities of 28 percent or less are expected.",
        "areaDesc": "Cherokee; Forsyth; Cobb",
        "severity": "Moderate",
        "messageType": message_type,
        "sent": sent,
        "effective": sent,
        "expires": EXPIRATION,
        "references": [{"identifier": ref} for ref in references],
    }


def _empty_tar_gz():
    """Stand-in for current_all.tar.gz; main() reads the shapefile separately."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz"):
        pass
    return buffer.getvalue()


def _shapefile_rows(cap_ids, polygons):
    """Rows of current_all.shp, without the columns the ingest does not read."""
    return gp.GeoDataFrame(
        {
            "CAP_ID": list(cap_ids),
            "URL": "https://api.weather.gov/alerts/example",
            "ISSUANCE": ORIGINAL_SENT,
            "EXPIRATION": EXPIRATION,
            "PROD_TYPE": "Special Weather Statement",
            "WFO": "KFFC",
            "SIG": "",
        },
        geometry=list(polygons),
        crs="EPSG:4326",
    )


def _ingest_and_read(
    monkeypatch, tmp_path, shapefile_rows, active_alerts, cap_xml=None
):
    """Run the ingest offline and return a function giving the alerts the API
    reads from the published store at a location. cap_xml is what the
    per-alert .cap address serves; without it, a request there fails the test.
    """

    class FakeWxAPI:
        def __init__(self, useragent_id):
            pass

        def active_alerts(self, return_format=None):
            return {"@graph": active_alerts}

    tar_bytes = _empty_tar_gz()

    def fake_get(url, *args, **kwargs):
        if url.endswith("current_all.tar.gz"):
            content = tar_bytes
        else:
            # When every shapefile row has an active record, a .cap fetch would
            # mean a superseded message was being added back.
            assert cap_xml is not None, url
            content = cap_xml
        return type("Response", (), {"content": content})()

    monkeypatch.setattr(nws.requests, "get", fake_get)
    monkeypatch.setattr(nws.gp, "read_file", lambda path: shapefile_rows.copy())
    monkeypatch.setattr(nws.nwswx, "WxAPI", FakeWxAPI)

    process_dir = tmp_path / "process"
    forecast_dir = tmp_path / "forecast"
    monkeypatch.setattr(nws, "forecast_process_dir", str(process_dir))
    monkeypatch.setattr(nws, "tmpDIR", str(process_dir / "Downloads"))
    monkeypatch.setattr(nws, "forecast_path", str(forecast_dir))
    monkeypatch.setattr(nws, "historic_path", str(tmp_path / "history"))
    monkeypatch.setattr(nws, "saveType", "Download")
    # main() grids the CONUS at 0.025 degrees (~2.6M points). Shrink both the
    # ingest grid and the API's matching lookup axes to the same 2x2 grid.
    monkeypatch.setattr(
        nws,
        "np",
        type(
            "SmallGridNumpy",
            (),
            {
                "arange": staticmethod(
                    lambda start, stop, step: GRID_LONS if start < 0 else GRID_LATS
                ),
                "meshgrid": staticmethod(np.meshgrid),
            },
        ),
    )
    monkeypatch.setattr(alerts, "NWS_ALERT_LONS", GRID_LONS)
    monkeypatch.setattr(alerts, "NWS_ALERT_LATS", GRID_LATS)

    nws.main()

    published = forecast_dir / nws.ingestVersion
    version = json.loads((published / "NWS_Alerts.current.json").read_text())["store"]
    alert_grid = zarr.open_array(str(published / version), mode="r")

    def read_alerts(lat, lon):
        return alerts._read_nws_alerts(
            lat=lat,
            az_lon=lon,
            alerts_zarr=alert_grid,
            now_utc=datetime.datetime(2026, 10, 22, 12, 0, tzinfo=datetime.UTC),
            logger=logging.getLogger(__name__),
            loc_tag="test",
        )

    return read_alerts


@pytest.mark.parametrize(
    ("shapefile_polygons", "active_alerts", "cell_times", "other_cell_times"),
    [
        # Issue 698: original, RESENT copy and correction all active, and the
        # correction listed on overlapping polygons; one alert must remain.
        pytest.param(
            [
                (ORIGINAL_ID, ZONE),
                (RESENT_ID, ZONE),
                (CORRECTION_ID, ZONE),
                (CORRECTION_ID, box(-84.6, 34.05, -84.4, 34.2)),
            ],
            [
                _active_alert(ORIGINAL_ID, ORIGINAL_SENT, []),
                _active_alert(RESENT_ID, ORIGINAL_SENT, []),
                _active_alert(
                    CORRECTION_ID, CORRECTION_EFFECTIVE, [ORIGINAL_ID], "Update"
                ),
            ],
            [CORRECTION_EFFECTIVE],
            [],
            id="resent-and-corrected",
        ),
        # Race between the two downloads: the update is active but has no
        # shapefile polygons yet, so the original must keep covering its area.
        pytest.param(
            [(ORIGINAL_ID, ZONE)],
            [
                _active_alert(ORIGINAL_ID, ORIGINAL_SENT, []),
                _active_alert(
                    CORRECTION_ID, CORRECTION_EFFECTIVE, [ORIGINAL_ID], "Update"
                ),
            ],
            [ORIGINAL_SENT],
            [],
            id="update-without-polygons-yet",
        ),
        # A cancellation needs no polygons of its own to remove the coverage.
        pytest.param(
            [(ORIGINAL_ID, ZONE)],
            [
                _active_alert(ORIGINAL_ID, ORIGINAL_SENT, []),
                _active_alert(
                    CORRECTION_ID, CORRECTION_EFFECTIVE, [ORIGINAL_ID], "Cancel"
                ),
            ],
            [],
            [],
            id="cancelled",
        ),
        # A newer message with the same text on other polygons must not take
        # the older message's alert away from cells only the older one covers.
        pytest.param(
            [(ORIGINAL_ID, ZONE), (CORRECTION_ID, OTHER_ZONE)],
            [
                _active_alert(ORIGINAL_ID, ORIGINAL_SENT, []),
                _active_alert(CORRECTION_ID, CORRECTION_EFFECTIVE, []),
            ],
            [ORIGINAL_SENT],
            [CORRECTION_EFFECTIVE],
            id="same-text-other-polygons",
        ),
    ],
)
def test_nws_alert_duplicates_and_superseded_messages(
    shapefile_polygons,
    active_alerts,
    cell_times,
    other_cell_times,
    tmp_path,
    monkeypatch,
):
    """Protect the ingest/API alert contract against issue 698 and its fix:
    NWS can keep an alert, a RESENT copy and its correction active together
    (each its own CAP message), and one alert can be listed on overlapping zone
    polygons. The API must see each alert once per cell, with the newest
    message's time, without the duplicate handling removing real coverage.
    """
    cap_ids, polygons = zip(*shapefile_polygons, strict=True)
    read_alerts = _ingest_and_read(
        monkeypatch, tmp_path, _shapefile_rows(cap_ids, polygons), active_alerts
    )

    def cell_alert_times(lat, lon):
        return [alert["time"] for alert in read_alerts(lat, lon)]

    def timestamps(times):
        return [int(datetime.datetime.fromisoformat(t).timestamp()) for t in times]

    assert cell_alert_times(34.1, -84.5) == timestamps(cell_times)
    assert cell_alert_times(35.0, -84.0) == timestamps(other_cell_times)


# An active alert CAP, without the elements CAP makes optional: <headline>,
# <description> and <effective>.
CAP_WITHOUT_OPTIONAL_TEXT = f"""
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
  <sent>{ORIGINAL_SENT}</sent>
  <info>
    <event>Wind Advisory</event>
    <severity>Minor</severity>
    <expires>{EXPIRATION}</expires>
    <area><areaDesc>Fulton; DeKalb</areaDesc></area>
  </info>
</alert>
""".encode()


@pytest.mark.parametrize(
    ("record", "shapefile", "cap_xml", "shown"),
    [
        pytest.param(
            {"description": None},
            {},
            None,
            {"description": "Special Weather Statement issued October 22"},
            id="no-description",
        ),
        pytest.param(
            {"areaDesc": None, "severity": " ", "event": None},
            {},
            None,
            {"regions": ["KFFC"], "severity": ""},
            id="no-area-severity-or-event",
        ),
        pytest.param(
            {"effective": None}, {"EXPIRATION": None}, None, {}, id="times-elsewhere"
        ),
        pytest.param({}, {"URL": None}, None, {}, id="no-url"),
        pytest.param(
            {"description": "Wind | Gusts\n\n20 }{ 35", "areaDesc": "Cherokee|Cobb"},
            {},
            None,
            {
                "description": "Wind \u00a6 Gusts\n\n20 } { 35",
                "regions": ["Cherokee\u00a6Cobb"],
            },
            id="separators-in-text",
        ),
        # Asking for the .cap here would fail the test (cap_xml is None).
        pytest.param({"headline": None}, {}, None, {}, id="no-headline"),
        pytest.param(
            None,
            {},
            CAP_WITHOUT_OPTIONAL_TEXT,
            {
                "title": "Wind Advisory",
                "description": "Wind Advisory",
                "regions": ["Fulton", "DeKalb"],
                "severity": "Minor",
            },
            id="not-in-active-list",
        ),
        # Statements have no office or significance code in the shapefile.
        pytest.param(
            None,
            {"WFO": None, "SIG": None},
            b"not XML",
            {
                "description": "Special Weather Statement",
                "regions": [""],
                "severity": "",
            },
            id="cap-unreadable",
        ),
    ],
)
def test_incomplete_nws_alert_is_still_shown(
    record, shapefile, cap_xml, shown, tmp_path, monkeypatch
):
    """A person under an alert must see it, with its own text, even when NWS
    leaves a field empty or uses the store's separators in the text. Such alerts
    were dropped without a log line, or lost their description and area to a
    product name and an office code.
    """
    shapefile_rows = _shapefile_rows([ORIGINAL_ID], [ZONE]).assign(**shapefile)
    other_alert = _active_alert(RESENT_ID, ORIGINAL_SENT, [])
    active_alerts = [other_alert]
    if record is not None:
        active_alerts.append(_active_alert(ORIGINAL_ID, ORIGINAL_SENT, []) | record)

    read_alerts = _ingest_and_read(
        monkeypatch, tmp_path, shapefile_rows, active_alerts, cap_xml
    )

    expected = {
        "title": "Special Weather Statement",
        "regions": ["Cherokee", "Forsyth", "Cobb"],
        "severity": "Moderate",
        "time": int(datetime.datetime.fromisoformat(ORIGINAL_SENT).timestamp()),
        "expires": int(datetime.datetime.fromisoformat(EXPIRATION).timestamp()),
        "description": "Relative humidities of 28 percent or less are expected.",
        "uri": "https://forecast.weather.gov/MapClick.php?lon=-84.5&lat=34.1",
    }
    assert read_alerts(34.1, -84.5) == [expected | shown]


def test_nws_alert_without_a_usable_time_is_logged(tmp_path, monkeypatch, caplog):
    """The API cannot show an alert without an expiry time. The log must name
    it, or a missing alert leaves no trace anywhere.
    """
    record = _active_alert(ORIGINAL_ID, ORIGINAL_SENT, []) | {"expires": None}

    read_alerts = _ingest_and_read(
        monkeypatch,
        tmp_path,
        _shapefile_rows([ORIGINAL_ID], [ZONE]).assign(EXPIRATION=None),
        [record],
    )

    assert read_alerts(34.1, -84.5) == []
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert ORIGINAL_ID in warnings[0]


OPTIONAL_FIELDS = set(_active_alert(ORIGINAL_ID, ORIGINAL_SENT, [])) - {"id"}


@pytest.mark.parametrize(
    ("absent", "description"),
    [
        *(
            pytest.param(
                {field},
                "Special Weather Statement issued October 22"
                if field == "description"
                else "Relative humidities of 28 percent or less are expected.",
                id=field,
            )
            for field in sorted(OPTIONAL_FIELDS)
        ),
        pytest.param(OPTIONAL_FIELDS, "Special Weather Statement", id="all-but-id"),
        # An empty list: the alerts are known from the shapefile and their .cap
        pytest.param(None, "Wind Advisory", id="no-active-records"),
    ],
)
def test_field_absent_from_every_active_alert(
    absent, description, tmp_path, monkeypatch
):
    """A field that no active alert has must not stop the job: it ended with a
    KeyError, and no US alert was refreshed until some alert had the field again.
    """
    active_alerts = []
    if absent is not None:
        record = _active_alert(ORIGINAL_ID, ORIGINAL_SENT, [])
        active_alerts = [{k: v for k, v in record.items() if k not in absent}]

    read_alerts = _ingest_and_read(
        monkeypatch,
        tmp_path,
        _shapefile_rows([ORIGINAL_ID], [ZONE]),
        active_alerts,
        CAP_WITHOUT_OPTIONAL_TEXT if absent is None else None,
    )

    assert [a["description"] for a in read_alerts(34.1, -84.5)] == [description]
