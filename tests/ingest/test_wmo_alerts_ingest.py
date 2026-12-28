"""WMO alert ingest: catalog feed discovery, CAP parsing and grid output."""

import asyncio
import datetime
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from API import alerts
from ingest import WMO_Alerts_Local as wmo

CAP_XML = """
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
  <identifier>alert-1</identifier>
  <info>
    <language>en</language>
    <event>Wind warning</event>
    <description>Strong winds expected.</description>
    <severity>Severe</severity>
    <urgency>Expected</urgency>
    <effective>2026-10-14T10:00:00+00:00</effective>
    <expires>2026-10-15T10:00:00+00:00</expires>
    <area>
      <areaDesc>Test region</areaDesc>
      <polygon>0,0 0,1 1,1 1,0 0,0</polygon>
    </area>
  </info>
</alert>
"""


def _mock_downloads(
    monkeypatch,
    feed_xml=None,
    current=True,
    extra_feeds=None,
    cap_xml=CAP_XML,
    catalog_agency="test-agency",
    catalog_id="alert-1",
):
    """Serve a one-agency WMO catalog whose feed(s) point at cap_xml, offline.
    catalog_agency is the prefix the alert list files the alert under, and
    catalog_id the id it lists for it."""
    calls = []
    feed_url = "https://agency.example/feed"
    cap_url = "https://agency.example/alert.xml"
    feeds = {feed_url: feed_xml, **(extra_feeds or {})}

    # The catalog has served NaN (a float) where a URL belongs, which once
    # failed every run with "'float' object has no attribute 'split'". The
    # malformed records below must be skipped without losing test-agency.
    async def fetch_json(session, url, timeout):
        if url.endswith("sources.json"):
            return {
                "sources": [
                    {
                        "source": {
                            "sourceId": "test-agency",
                            "capAlertFeedStatus": "operating",
                            "capAlertFeed": ", ".join(feeds),
                        }
                    },
                    {
                        "source": {
                            "sourceId": "nan-feed-agency",
                            "capAlertFeedStatus": "operating",
                            "capAlertFeed": float("nan"),
                        }
                    },
                ]
            }
        assert url.endswith("wmo_all.json")
        return {
            "items": [
                {"id": catalog_id, "capURL": f"{catalog_agency}/alert.xml"},
                {"id": "alert-2", "capURL": float("nan"), "url": float("nan")},
                {"id": "alert-3", "capURL": "nan-feed-agency/alert.xml"},
            ]
            if current
            else []
        }

    async def fetch_text(session, url, timeout):
        calls.append(url)
        assert url in {*feeds, cap_url}
        return feeds.get(url, cap_xml)

    monkeypatch.setattr(wmo, "_fetch_json", fetch_json)
    monkeypatch.setattr(wmo, "_fetch_text", fetch_text)
    monkeypatch.setattr(wmo, "load_meteoalarm_geocodes", lambda: None)
    return calls


RSS_FEED = """<rss><channel><item>
  <link>https://agency.example/alert.xml</link><guid>alert-1</guid>
</item></channel></rss>"""

FEED_URL = "https://agency.example/feed"
SECOND_FEED_URL = "https://agency.example/second-feed"
CAP_URL = "https://agency.example/alert.xml"


@pytest.mark.parametrize(
    ("feed_xml", "extra_feeds", "expected_calls"),
    [
        pytest.param(RSS_FEED, None, [FEED_URL, CAP_URL], id="rss"),
        pytest.param(
            """<feed xmlns="http://www.w3.org/2005/Atom"
                    xmlns:cap="urn:oasis:names:tc:emergency:cap:1.2">
              <entry>
                <id>https://agency.example/alert.xml?index_area=0</id>
                <cap:identifier>alert-1</cap:identifier>
                <link href="https://agency.example/map" type="text/html"/>
                <link href="https://agency.example/alert.xml" type="application/cap+xml"/>
              </entry>
              <entry>
                <id>https://agency.example/alert.xml?index_area=1</id>
                <cap:identifier>alert-1</cap:identifier>
                <link href="https://agency.example/alert.xml" type="application/cap+xml"/>
              </entry>
            </feed>""",
            None,
            [FEED_URL, CAP_URL],
            id="meteoalarm-atom",
        ),
        pytest.param(
            """<feed xmlns="http://www.w3.org/2005/Atom">
              <entry>
                <id>tag:agency.example,2026-10-14:feed.atom/alert-1</id>
                <link href="https://agency.example/alert.xml" rel="alternate"/>
              </entry>
              <entry>
                <id>tag:agency.example,2026-10-14:feed.atom/alert-1</id>
                <link href="https://agency.example/alert.xml" rel="alternate"/>
              </entry>
              <entry>
                <id>tag:agency.example,2026-10-14:feed.atom/old-alert</id>
                <link href="https://agency.example/expired.xml" rel="alternate"/>
              </entry>
            </feed>""",
            None,
            [FEED_URL, CAP_URL],
            id="canadian-atom",
        ),
        pytest.param(
            RSS_FEED,
            {SECOND_FEED_URL: RSS_FEED},
            [FEED_URL, SECOND_FEED_URL, CAP_URL],
            id="two-feeds-same-cap",
        ),
        pytest.param(
            None,
            {SECOND_FEED_URL: RSS_FEED},
            [FEED_URL, SECOND_FEED_URL, CAP_URL],
            id="first-feed-down",
        ),
    ],
)
def test_ingest_uses_catalog_feed_and_fetches_current_cap_once(
    monkeypatch, feed_xml, extra_feeds, expected_calls
):
    """Agencies publish RSS, MeteoAlarm Atom (one entry per area) and Canadian
    Atom feeds, sometimes several per agency. Every format must resolve to the
    current CAP, fetch it exactly once (no duplicate alerts, no wasted
    requests), skip non-current CAPs, and survive one feed being unavailable.
    """
    calls = _mock_downloads(monkeypatch, feed_xml, extra_feeds=extra_feeds)

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == expected_calls
    assert len(result) == 1
    row = result.iloc[0]
    assert row["source_id"] == "test-agency"
    assert row["event"] == "Wind warning"
    assert row["URL"] == CAP_URL
    assert result.geometry.iloc[0].area == 1
    assert result.crs.to_epsg() == 4326


def test_feed_item_must_be_a_current_alert_of_its_own_agency(monkeypatch):
    """A feed may only publish alerts the catalog lists for its own agency.
    alert-3 is current, but for nan-feed-agency: if test-agency's feed carries
    that id, matching against every agency's ids would publish its CAP under
    another agency's catalog entry, unverified.
    """
    feed_xml = RSS_FEED.replace("<guid>alert-1</guid>", "<guid>alert-3</guid>")
    calls = _mock_downloads(monkeypatch, feed_xml)

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == [FEED_URL]
    assert result.empty


def test_short_guid_matches_only_a_whole_catalog_id_segment(monkeypatch):
    """Regression: Trinidad and Tobago's guids reduce to bare numbers ("874"
    for catalog id oid:2.49.0.1.780.0.874), and a substring test also matched
    older items such as "87" or "780", fetching hundreds of old CAPs.
    """
    feed_xml = """<rss><channel>
      <item><link>https://agency.example/alert.xml</link>
        <guid>https://agency.example/feed/874.xml</guid></item>
      <item><link>https://agency.example/old-alert.xml</link>
        <guid>https://agency.example/feed/87.xml</guid></item>
    </channel></rss>"""
    # Trinidad's CAP identifier is the full catalog id, not the short guid.
    catalog_id = "oid:2.49.0.1.780.0.874"
    calls = _mock_downloads(
        monkeypatch,
        feed_xml,
        catalog_id=catalog_id,
        cap_xml=CAP_XML.replace("alert-1", catalog_id),
    )

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == [FEED_URL, CAP_URL]
    assert len(result) == 1


def test_cap_must_be_the_catalog_record_its_feed_item_named(monkeypatch):
    """A feed item's guid only names the message its link should serve.
    BMKG (Indonesia) links have served an older message than their guid, one
    no longer in the catalog; it must not be published as the current alert.
    """
    calls = _mock_downloads(
        monkeypatch, RSS_FEED, cap_xml=CAP_XML.replace("alert-1", "older-alert")
    )

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == [FEED_URL, CAP_URL]
    assert result.empty


def test_dwd_style_feed_matches_catalog(monkeypatch):
    """Regression: every DWD alert was skipped. The catalog files DWD's alerts
    under de-dwd-de while its source is de-dwd-en, and DWD's RSS guid is the
    CAP URL rather than the CAP identifier the catalog lists.
    """
    feed_xml = RSS_FEED.replace(
        "<guid>alert-1</guid>", "<guid>https://agency.example/feed/alert-1.xml</guid>"
    )
    calls = _mock_downloads(monkeypatch, feed_xml, catalog_agency="test-agency-de")
    monkeypatch.setattr(wmo, "_fetch_json", _rename_source(wmo._fetch_json))

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == [FEED_URL, CAP_URL]
    assert result["source_id"].tolist() == ["test-agency-en"]


def _rename_source(fetch_json):
    """Give the mocked catalog's test-agency source a language suffix."""

    async def renamed(session, url, timeout):
        data = await fetch_json(session, url, timeout)
        for entry in data.get("sources", []):
            if entry["source"]["sourceId"] == "test-agency":
                entry["source"]["sourceId"] = "test-agency-en"
        return data

    return renamed


def test_empty_ingest_keeps_alert_columns(monkeypatch):
    """With no current alerts the GeoDataFrame must still carry the full alert
    schema, otherwise main()'s spatial join and string build raise KeyError
    and no (blank) alert grid is published.
    """
    calls = _mock_downloads(monkeypatch, current=False)

    result = asyncio.run(wmo.gather_cap_polygons_async())

    assert calls == []
    assert result.empty
    assert set(result.columns) == {*wmo.ALERT_COLUMNS, "geometry"}


CAP_AREA = CAP_XML[CAP_XML.index("    <area>") : CAP_XML.index("  </info>")]
INSIDE_CELL = (
    "Wind warning}{Strong winds expected.}{Test region}"
    "{2026-10-14T10:00:00+00:00}{2026-10-15T10:00:00+00:00}{Severe}"
    "{https://agency.example/alert.xml}{}{"
)


@pytest.mark.parametrize(
    ("current", "cap_xml", "inside_cell"),
    [
        pytest.param(False, CAP_XML, "", id="no-alerts-blank-grid"),
        pytest.param(True, CAP_XML, INSIDE_CELL, id="alert-written-inside-polygon"),
        pytest.param(
            True,
            CAP_XML.replace(CAP_AREA, CAP_AREA + CAP_AREA),
            INSIDE_CELL,
            id="repeated-area-written-once",
        ),
        pytest.param(
            True,
            CAP_XML.replace(
                CAP_AREA, CAP_AREA + CAP_AREA.replace("Test region", "Next region")
            ),
            INSIDE_CELL.replace("Test region", "Test region; Next region"),
            id="overlapping-areas-merged",
        ),
        pytest.param(
            True,
            CAP_XML.replace(
                "Strong winds expected.", "Strong winds expected. Gusts: ~ 90 km/h"
            ),
            INSIDE_CELL.replace(
                "Strong winds expected.", "Strong winds expected. Gusts: \u223c 90 km/h"
            ),
            id="tilde-in-text-escaped",
        ),
        pytest.param(
            True,
            CAP_XML.replace("<description>Strong winds expected.</description>", ""),
            INSIDE_CELL.replace("Strong winds expected.", "Wind warning"),
            id="only-event-name",
        ),
        pytest.param(
            True,
            CAP_XML.replace("<event>Wind warning</event>", "<event/>"),
            INSIDE_CELL.replace("Wind warning", "Weather Alert"),
            id="only-description",
        ),
        pytest.param(
            True,
            CAP_XML.replace(
                "<event>Wind warning</event>", "<headline>Windy</headline>"
            ).replace("<description>Strong winds expected.</description>", ""),
            INSIDE_CELL.replace("Wind warning", "Windy").replace(
                "Strong winds expected.", "Windy"
            ),
            id="only-headline",
        ),
    ],
)
def test_main_writes_alert_grid(tmp_path, monkeypatch, current, cap_xml, inside_cell):
    """Protect the WMO_Alerts.zarr contract the API reads: each grid cell holds
    the "}{"-delimited fields of every alert whose polygon contains it, once
    even when a CAP repeats an area or has overlapping areas (else the API
    shows duplicate alerts; overlapping areas list both regions), with any "~"
    in alert text escaped (the API splits alerts on "~"; DWD writes
    "Minimum temperature: ~ -2 °C"), and
    cells outside all alerts (or every cell when nothing is active) are "".
    One alert without a description or headline once stopped the whole job, so
    an alert with missing text must be written and shown with what it does have.
    """
    _mock_downloads(monkeypatch, RSS_FEED, current=current, cap_xml=cap_xml)
    process_dir = tmp_path / "process"
    forecast_dir = tmp_path / "forecast"
    monkeypatch.setattr(wmo, "forecast_process_dir", str(process_dir))
    monkeypatch.setattr(wmo, "forecast_path", str(forecast_dir))
    monkeypatch.setattr(wmo, "historic_path", str(tmp_path / "history"))
    monkeypatch.setattr(wmo, "save_type", "Download")
    # main() hard-codes a global 0.0625 degree grid (~13M points). Swap the
    # module's np for a 2x2 grid at lat/lon {0.5, 2.0} so only (0.5, 0.5)
    # falls inside the unit-square alert polygon.
    monkeypatch.setattr(
        wmo,
        "np",
        SimpleNamespace(
            arange=lambda start, stop, step: np.array([0.5, 2.0]),
            meshgrid=np.meshgrid,
        ),
    )

    wmo.main()

    published = forecast_dir / wmo.ingest_version
    version = json.loads((published / "WMO_Alerts.current.json").read_text())["store"]
    result = zarr.open_array(str(published / version), mode="r")
    # Rows are latitude, columns longitude.
    expected = np.array([[inside_cell, ""], ["", ""]], dtype=object)
    np.testing.assert_array_equal(result[:], expected)
    shown = alerts._read_wmo_alerts(
        wmo_alert_data=result[0, 0],
        read_wmo_alerts=True,
        now_utc=datetime.datetime(2026, 10, 14, 12, 0, tzinfo=datetime.UTC),
        logger=logging.getLogger(__name__),
        loc_tag="test",
    )
    assert [[alert["title"], alert["description"]] for alert in shown] == (
        [inside_cell.split("}{")[:2]] if inside_cell else []
    )
    assert not process_dir.exists()


def test_cap_keeps_first_language_and_all_its_info_blocks():
    """Multilingual CAPs repeat each <info> per language; only the first
    language may be kept (else every alert appears 2-3 times), but all of its
    <info> blocks must be kept even when other languages are interleaved.
    """
    first_info = CAP_XML[CAP_XML.index("  <info>") : CAP_XML.index("</alert>")]
    other_language = first_info.replace(
        "<language>en</language>", "<language>fr</language>"
    )
    cap_xml = CAP_XML.replace(
        "</alert>", other_language + other_language + first_info + "</alert>"
    )

    result = wmo._extract_polygons_from_cap(cap_xml, "test-agency", "test.xml")

    assert [row[1] for row in result] == ["Wind warning", "Wind warning"]


def _cap_with(cap_xml=CAP_XML, header="", category=None):
    """CAP_XML with extra <alert> header elements and an <info> category."""
    if header:
        cap_xml = cap_xml.replace("<info>", header + "\n  <info>", 1)
    if category:
        cap_xml = cap_xml.replace(
            "<event>", f"<category>{category}</category>\n    <event>"
        )
    return cap_xml


_RESCUE_CAP = _cap_with(category="Rescue")
# A French non-weather <info> block, followed by the start of the next block.
FRENCH_RESCUE_INFO = (
    _RESCUE_CAP[_RESCUE_CAP.index("  <info>") : _RESCUE_CAP.index("</alert>")].replace(
        "<language>en</language>", "<language>fr</language>"
    )
    + "  <info>"
)


@pytest.mark.parametrize(
    ("cap_xml", "source_id", "kept"),
    [
        pytest.param(_cap_with(category="Met"), "test-agency", True, id="met"),
        pytest.param(
            _cap_with(category="Rescue"), "ca-msc-xx", False, id="amber-alert"
        ),
        pytest.param(
            _cap_with(category="Geo"), "ca-msc-xx", False, id="earthquake-geo"
        ),
        pytest.param(_cap_with(category="Geo"), "no-nve-xx", True, id="nve-flood"),
        pytest.param(
            _cap_with(header="<status>Test</status>", category="Met"),
            "ca-msc-xx",
            False,
            id="test-message",
        ),
        pytest.param(
            _cap_with(header="<msgType>Cancel</msgType>", category="Met"),
            "test-agency",
            False,
            id="cancelled",
        ),
        pytest.param(
            _cap_with(category="Met").replace("  <info>", FRENCH_RESCUE_INFO, 1),
            "ca-msc-xx",
            True,
            id="rejected-first-language-does-not-hide-met-block",
        ),
    ],
)
def test_cap_keeps_only_active_weather_alerts(cap_xml, source_id, kept):
    """Regression for an Ontario AMBER alert served as a weather alert: the
    Canadian catalog feed is the whole NAAD public-alerting system. Only
    weather (CAP "Met", plus NVE's hydrological "Geo") alerts that are real
    (status Actual) and not cancellations may be gridded.
    """
    result = wmo._extract_polygons_from_cap(cap_xml, source_id, "test.xml")

    assert bool(result) == kept
