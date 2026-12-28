"""
Alexander Rey, October 2025

NOTE: This script processes alerts where the CAP contains polygon data or geocode information.
NOTE: Geocodes (EMMA_ID) are automatically converted to polygons using MeteoAlarm geocodes.
NOTE: US Alerts are handled separately in NWS_Alerts_Local.py, since polygons are not always included in the CAP messages.

Retrieve CAP alert polygons and geocodes from all RSS feeds and return them as a GeoDataFrame.

This convenience function automates the entire workflow:

1. Download the WMO ``sources.json`` file to determine which feed
   identifiers are currently operational.
2. Load MeteoAlarm geocodes bundled with the project for
   improved EMMA_ID to polygon mapping.
3. For each active ``sourceId``, fetch the RSS or Atom feed advertised
   by its ``capAlertFeed`` entry in the WMO source catalog.
4. Parse each feed for item links and download every CAP XML
   document referenced.
5. Extract all polygons and geocodes defined in the CAP documents.
6. Convert EMMA_ID geocodes to polygon geometries when MeteoAlarm data provides a match.
7. Assemble them into a ``geopandas.GeoDataFrame`` with columns for
   ``source_id``, ``event``, ``area_desc``, ``geocode_name``, ``geocode_value`` and a geometry column.

Parameters
----------
timeout : float, optional
    Socket timeout (in seconds) applied to HTTP requests.  A value
    of 30 seconds is used by default.

Returns
-------
geopandas.GeoDataFrame
    A GeoDataFrame where each row corresponds to a single polygon
    extracted from a CAP message or converted from a geocode.  The geometry column contains
    ``shapely.geometry.Polygon`` objects in EPSG:4326. Geocode information
    is included in ``geocode_name`` and ``geocode_value`` columns when available.

Notes
-----
* If a feed or CAP message fails to download or parse, the error
  is logged and processing continues with subsequent feeds.
* The function may take several minutes to run depending on the
  number of feeds and the volume of CAP alerts published.
* Polygons are not simplified or validated beyond ensuring that
  they contain at least three vertices and are closed.
* Geocode information (EMMA_ID) is extracted and converted to polygon geometries when
    MeteoAlarm geocodes provide a match.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import shutil
import sys
from collections.abc import Iterable
from xml.etree import ElementTree as ET

import aiohttp
import geopandas as gpd
import numpy as np
import pandas as pd
import zarr
from pyogrio.errors import DataSourceError
from shapely.geometry import Polygon
from zarr.core.dtype import VariableLengthUTF8

from API.constants.shared_const import INGEST_VERSION_STR
from API.ingest_utils import (
    FINAL_CHUNK_SIZES,
    FINAL_SHARD_SIZES,
    close_store,
    open_remote,
    publish_store,
)

# List of supported geocodes
SUPPORTED_GEOCODES = {
    "EMMA_ID",
    "NUTS3",
    "NUTS2",
    "WARNCELL",
    "FIPS",
    "WARNCELLID",
    "CISORP",
}

# Only weather alerts are served. Some catalog feeds are national public-alerting
# aggregators rather than weather-service feeds: Canada's ca-msc-xx feed is the
# whole NAAD system, which also carries AMBER alerts (CAP category "Rescue"),
# police and civil emergencies, earthquake early warnings and test messages.
# An <info> block is kept only if one of its CAP categories is "Met".
WEATHER_CAP_CATEGORIES = {"met"}
# NVE (Norway's water resources directorate) files its flood, landslide and
# avalanche warnings under CAP category "Geo". These are weather-driven, unlike
# the earthquake, tsunami and volcano alerts other agencies file as "Geo", so
# "Geo" is accepted from NVE only.
HYDROLOGICAL_GEO_SOURCES = {"no-nve-xx"}
# CAP <status> values other than "Actual" (Exercise, System, Test, Draft) are not
# real alerts, and a "Cancel" message ends an alert rather than issuing one.
NON_ALERT_MSG_TYPES = {"cancel", "ack", "error"}

ALERT_COLUMNS = [
    "source_id",
    "event",
    "description",
    "severity",
    "effective",
    "expires",
    "area_desc",
    "URL",
    "geocode_name",
    "geocode_value",
]
# Fields of a grid-cell alert entry that API/alerts.py reads (event through URL);
# the geocode fields after them are written but not served.
WMO_ALERT_API_FIELDS = 7
# Position of area_desc in a grid-cell alert entry (served as "regions").
AREA_DESC_FIELD = 2
# Stands in for "~" (the grid-cell alert separator) in alert text: U+223C,
# TILDE OPERATOR, which reads the same as "approximately".
ALERT_TEXT_TILDE = "\u223c"
# Title of an alert whose CAP has neither an event name nor a headline.
UNNAMED_ALERT_TITLE = "Weather Alert"

# The alert data files live with the API package, one level up from ingest/
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "API", "data"
)
METEOALARM_ALIASES_PATH = os.path.join(DATA_DIR, "meteoalarm_aliases.csv")
METEOALARM_GEOJSON_PATH = os.path.join(DATA_DIR, "meteoalarm_geocodes.json")

# %% Setup paths and parameters
ingest_version = INGEST_VERSION_STR

forecast_process_dir = os.getenv(
    "forecast_process_dir", default="/mnt/nvme/data/WMO_Alerts"
)
forecast_process_path = forecast_process_dir + "/WMO_Alerts_Process"
hist_process_path = forecast_process_dir + "/WMO_Alerts_Historic"

forecast_path = os.getenv("forecast_path", default="/mnt/nvme/data/Prod/WMO_Alerts")
historic_path = os.getenv("historic_path", default="/mnt/nvme/data/History/WMO_Alerts")


save_type = os.getenv("save_type", default="Download")
aws_access_key_id = os.environ.get("AWS_KEY", "")
aws_secret_access_key = os.environ.get("AWS_SECRET", "")

# Configure a basic logger for debug output.  Consumers of this module
# can override or extend the logging configuration as needed.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _cap_text(elem, tag: str, ns: dict) -> str:
    """Get text for a CAP tag under elem, handling namespaces gracefully."""
    if ns:  # e.g., {'cap': 'urn:oasis:names:tc:emergency:cap:1.2'}
        # Use the prefix and pass the mapping
        return (elem.findtext(f"cap:{tag}", default="", namespaces=ns) or "").strip()
    # No namespace: plain tag
    return (elem.findtext(tag, default="") or "").strip()


def _extract_polygons_from_cap(
    cap_xml: str,
    source_id: str,
    cap_link: str,
    expected_identifiers: set[str] | None = None,
):
    """Parse a CAP message into one row per polygon or geocode.

    expected_identifiers are the catalog ids the feed item was matched to; the
    CAP is skipped unless its <identifier> is one of them.
    """
    results = []

    try:
        root = ET.fromstring(cap_xml)
    except ET.ParseError as exc:
        logger.warning("Failed to parse %s: %s", source_id, exc)
        return results

    # Detect namespace (CAP 1.1 or 1.2)
    ns = {"cap": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}

    # The feed item's guid only says which message the link should serve.
    # Check that the CAP fetched is that catalog record: BMKG (Indonesia) links
    # have served an older message than the one their guid names.
    if expected_identifiers is not None:
        identifier = _cap_text(root, "identifier", ns)
        if identifier not in expected_identifiers:
            logger.info(
                "Skipping %s CAP %s: identifier %r is not the catalog alert %s",
                source_id,
                cap_link,
                identifier,
                sorted(expected_identifiers),
            )
            return results

    # Test, exercise and cancellation messages are not active alerts. Both
    # fields are required by CAP, but tolerate feeds that omit them.
    status = _cap_text(root, "status", ns)
    msg_type = _cap_text(root, "msgType", ns)
    if (status and status.lower() != "actual") or (
        msg_type.lower() in NON_ALERT_MSG_TYPES
    ):
        logger.debug(
            "Skipping %s CAP %s (status=%s, msgType=%s)",
            source_id,
            cap_link,
            status,
            msg_type,
        )
        return results

    allowed_categories = set(WEATHER_CAP_CATEGORIES)
    if source_id in HYDROLOGICAL_GEO_SOURCES:
        allowed_categories.add("geo")

    # --- Skip duplicate languages ---
    selected_language = None

    for info in root.findall(".//cap:info" if ns else ".//info", ns):
        # Drop non-weather alerts (see WEATHER_CAP_CATEGORIES). A block with no
        # category at all is kept: the catalog's sources are weather services,
        # and only the aggregator feeds mix in other alerts, which they categorize.
        # Filter before choosing the language, so a rejected block never decides it.
        categories = {
            (category.text or "").strip().lower()
            for category in info.findall("cap:category" if ns else "category", ns)
        }
        categories.discard("")
        if categories and not categories & allowed_categories:
            logger.debug(
                "Skipping non-weather %s alert %r (categories %s)",
                source_id,
                _cap_text(info, "event", ns),
                sorted(categories),
            )
            continue

        lang_elem = info.find("cap:language" if ns else "language", ns)
        lang = (
            (lang_elem.text or "").strip().lower()
            if lang_elem is not None
            else "unknown"
        )

        # Use only whatever language is first seen
        if selected_language is None:
            selected_language = lang
        elif lang != selected_language:
            continue  # Skip additional languages

        urgency = _cap_text(info, "urgency", ns)
        if urgency.lower() == "past":  # handle case-insensitive variants
            continue

        # All CAP feeds seem to have the event field, some have headline and description, some just one or the other
        # If there is a headline and description, use headline for event and description for description
        # If there is a headline but no description, use headline for description and event for event
        # If there is a description but no headline, use description for description and event for event
        # If there is neither, use the event name for both, so the alert is still shown
        # Blank strings count as missing
        headline = _cap_text(info, "headline", ns)
        event = _cap_text(info, "event", ns) or headline or UNNAMED_ALERT_TITLE
        description = _cap_text(info, "description", ns)

        description_text = description or headline or event

        if headline and description:
            event_text = headline
        else:
            event_text = event

        severity = _cap_text(info, "severity", ns)

        # If "effective" is in the CAP, use it; otherwise fall back to "onset"
        if _cap_text(info, "effective", ns):
            effective = _cap_text(info, "effective", ns)
        else:
            effective = _cap_text(info, "onset", ns)
        expires = _cap_text(info, "expires", ns)

        for area in info.findall("cap:area" if ns else "area", ns):
            area_desc = area.findtext(
                "cap:areaDesc" if ns else "areaDesc", "", ns
            ).strip()

            # Extract all geocode entries for this area
            geocode_entries: list[tuple[str | None, str | None]] = []
            seen_geocodes: set[tuple[str, str]] = set()
            for geocode_elem in area.findall("cap:geocode" if ns else "geocode", ns):
                value_name = geocode_elem.findtext(
                    "cap:valueName" if ns else "valueName", "", ns
                ).strip()
                value = geocode_elem.findtext(
                    "cap:value" if ns else "value", "", ns
                ).strip()
                if not value:
                    continue

                normalized = (value_name.upper(), value.upper())
                if normalized in seen_geocodes:
                    continue
                seen_geocodes.add(normalized)
                geocode_entries.append((value_name or None, value))

            # Process polygons if available
            has_polygon = False
            for poly_elem in area.findall("cap:polygon" if ns else "polygon", ns):
                polygon_text = (poly_elem.text or "").strip()
                if not polygon_text:
                    continue
                coords = []
                for part in polygon_text.replace(";", " ").split():
                    if "," in part:
                        lat_str, lon_str = part.split(",", 1)
                    else:
                        continue
                    try:
                        lat, lon = float(lat_str), float(lon_str)
                    except ValueError:
                        continue
                    coords.append((lon, lat))
                if len(coords) >= 3:
                    if coords[0] != coords[-1]:
                        coords.append(coords[0])
                    try:
                        poly = Polygon(coords)
                        has_polygon = True
                        # When polygon exists, create only ONE entry per polygon
                        # Geocodes are not needed since the polygon defines the area
                        results.append(
                            (
                                source_id,
                                event_text,
                                description_text,
                                severity,
                                effective,
                                expires,
                                area_desc,
                                poly,
                                cap_link,
                                "",
                                "",
                            )
                        )
                    except (ValueError, TypeError) as e:
                        logger.warning("Polygon construction failed: %s", e)
                        continue

            # If no polygon was found but geocode exists, still create an entry
            # Use a None/empty polygon placeholder - will be filtered later
            if not has_polygon:
                for geocode_name, geocode_value in geocode_entries:
                    if not geocode_name or not geocode_value:
                        continue
                    # Create a minimal point geometry as placeholder (0,0) - will be filtered
                    # This allows geocode-only alerts to be stored for future processing
                    results.append(
                        (
                            source_id,
                            event_text,
                            description_text,
                            severity,
                            effective,
                            expires,
                            area_desc,
                            None,  # No polygon geometry
                            cap_link,
                            geocode_name,
                            geocode_value,
                        )
                    )

    return results


def find_cap_expires(item, ns):
    # Try with a declared CAP namespace first (most correct)
    cap_uri = ns.get("cap")  # e.g., 'urn:oasis:names:tc:emergency:cap:1.2'
    if cap_uri:
        e = item.find(f"{{{cap_uri}}}expires")
        if e is not None and e.text:
            return e.text.strip()

    # Try using a prefix (works only if feed didn't declare ns and used literal tags)
    e = item.find("cap:expires")
    if e is not None and e.text:
        return e.text.strip()

    # Last resort: scan children and match by localname suffix
    for e in item.iter():
        if e.tag.endswith("expires") and e.text:
            return e.text.strip()

    return None


# %% WMO Alert Processing

# Async HTTP helpers
# -------------------------------
DEFAULT_TIMEOUT = 30
MAX_CONCURRENCY = 20  # tune between 8-32
MAX_RETRIES = 3
BACKOFF_BASE = 0.6


class HttpError(Exception):
    pass


async def _fetch_json(
    session: aiohttp.ClientSession, url: str, timeout: float = DEFAULT_TIMEOUT
) -> dict:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with asyncio.timeout(timeout):
                async with session.get(url) as resp:
                    if resp.status != 200:
                        raise HttpError(f"{url} -> {resp.status}")
                    return await resp.json()
        except (TimeoutError, aiohttp.ClientError, HttpError):
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(BACKOFF_BASE * attempt)


async def _fetch_text(
    session: aiohttp.ClientSession, url: str, timeout: float = DEFAULT_TIMEOUT
) -> str | None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with asyncio.timeout(timeout):
                async with session.get(url) as resp:
                    if resp.status != 200:
                        raise HttpError(f"{url} -> {resp.status}")
                    return await resp.text()
        except (TimeoutError, aiohttp.ClientError, HttpError):
            if attempt == MAX_RETRIES:
                return None
            await asyncio.sleep(BACKOFF_BASE * attempt)


# -------------------------------
# Parsing helpers
# -------------------------------
def _find_feed_namespaces(feed_bytes: bytes) -> dict[str, str]:
    ns = {}
    for event, elem in ET.iterparse(io.BytesIO(feed_bytes), events=("start-ns",)):
        prefix, uri = elem
        ns[prefix or "default"] = uri
    return ns


def _rss_item_links_and_guids(feed_content: bytes) -> list[tuple[str, str | None]]:
    """Read CAP links and identifiers from RSS and Atom alert feeds."""
    try:
        root = ET.fromstring(feed_content)
    except ET.ParseError:
        return []
    out = []
    for item in root.findall(".//item"):
        link = (item.findtext("link") or "").strip()
        guid = (item.findtext("guid") or "").strip() or None
        # DWD's guid is the CAP's URL, named after the CAP identifier that the
        # catalog lists; no catalog id is a URL, so reduce such guids to that name.
        if guid and guid.startswith(("http://", "https://")):
            guid = guid.rsplit("/", 1)[-1].removesuffix(".xml") or None
        if link:
            out.append((link, guid))

    atom_ns = "{http://www.w3.org/2005/Atom}"
    for entry in root.findall(f".//{atom_ns}entry"):
        links = entry.findall(f"{atom_ns}link")
        cap_link = next(
            (link for link in links if link.get("type") == "application/cap+xml"),
            None,
        )
        if cap_link is None:
            cap_link = next(
                (
                    link
                    for link in links
                    if link.get("rel", "alternate") == "alternate"
                    and link.get("type") != "text/html"
                ),
                None,
            )
        if cap_link is None or not cap_link.get("href"):
            continue

        # MeteoAlarm's Atom id identifies an area; cap:identifier identifies the alert.
        identifier = next(
            (
                child.text
                for child in entry
                if child.tag.startswith("{urn:oasis:names:tc:emergency:cap:")
                and child.tag.endswith("}identifier")
                and child.text
            ),
            entry.findtext(f"{atom_ns}id"),
        )
        identifier = (identifier or "").strip() or None
        # Canadian Atom ids wrap the CAP identifier in a tag URI.
        if identifier and identifier.startswith("tag:") and "/" in identifier:
            identifier = identifier.rsplit("/", 1)[-1]
        out.append((cap_link.get("href").strip(), identifier))
    return out


def _apply_meteoalarm_aliases(
    gdf: gpd.GeoDataFrame, alias_csv_path: str
) -> gpd.GeoDataFrame:
    """Duplicate MeteoAlarm polygons for alias codes defined in CSV."""
    if gdf is None or gdf.empty:
        return gdf

    if not alias_csv_path or not os.path.exists(alias_csv_path):
        logger.info(
            "MeteoAlarm alias file not found at %s; skipping alias expansion",
            alias_csv_path,
        )
        return gdf

    try:
        alias_df = pd.read_csv(alias_csv_path, dtype=str)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning(
            "Could not read MeteoAlarm alias CSV %s: %s", alias_csv_path, exc
        )
        return gdf

    if alias_df.empty:
        return gdf

    required_columns = {"CODE", "ALIAS_CODE"}
    missing_columns = required_columns.difference(alias_df.columns)
    if missing_columns:
        logger.warning(
            "MeteoAlarm alias CSV missing required columns: %s", missing_columns
        )
        return gdf

    alias_df = alias_df.dropna(subset=["CODE", "ALIAS_CODE"])
    if alias_df.empty:
        return gdf

    alias_df["CODE"] = alias_df["CODE"].str.strip().str.upper()
    alias_df["ALIAS_CODE"] = alias_df["ALIAS_CODE"].str.strip().str.upper()
    alias_df = alias_df[
        (alias_df["CODE"] != "")
        & (alias_df["CODE"] != "NAN")
        & (alias_df["ALIAS_CODE"] != "")
        & (alias_df["ALIAS_CODE"] != "NAN")
    ]
    if alias_df.empty:
        return gdf

    id_column = "code"
    if id_column is None:
        logger.warning(
            "Could not identify MeteoAlarm geocode column; skipping alias expansion"
        )
        return gdf

    normalized_codes = gdf[id_column].fillna("").astype(str).str.strip()
    normalized_upper = normalized_codes.str.upper()
    existing_codes = {code for code in normalized_upper if code}

    new_rows: list[pd.DataFrame] = []
    added_features = 0

    # Optional alias metadata columns
    alias_type_column = "ALIAS_TYPE" if "ALIAS_TYPE" in alias_df.columns else None

    for code_value, group in alias_df.groupby("CODE"):
        base_mask = normalized_upper == code_value
        if not base_mask.any():
            logger.debug(
                "Alias source code %s not present in MeteoAlarm dataset", code_value
            )
            continue

        base_rows = gdf.loc[base_mask]

        for _, alias_row in group.iterrows():
            alias_code = alias_row["ALIAS_CODE"]
            if alias_code == "NAN" or alias_code in existing_codes:
                continue

            alias_copy = base_rows.copy(deep=True)
            alias_copy[id_column] = alias_code

            if alias_type_column:
                alias_value = alias_row.get(alias_type_column, "")
                alias_value = (
                    alias_value.strip() if isinstance(alias_value, str) else alias_value
                )
            else:
                alias_value = None

            alias_copy["alias_type"] = alias_value
            alias_copy["alias_source_code"] = code_value

            new_rows.append(alias_copy)
            existing_codes.add(alias_code)
            added_features += len(alias_copy)

    if not new_rows:
        return gdf

    combined = pd.concat([gdf, *new_rows], ignore_index=True)
    logger.info(
        "Added %d MeteoAlarm alias polygons for %d alias definitions",
        added_features,
        len(new_rows),
    )
    return gpd.GeoDataFrame(combined, geometry=gdf.geometry.name, crs=gdf.crs)


def load_meteoalarm_geocodes() -> gpd.GeoDataFrame | None:
    """
    Load MeteoAlarm geocodes packaged with the repository.

    Returns
    -------
    GeoDataFrame or None
        A GeoDataFrame with MeteoAlarm regions and EMMA_ID codes, or None if loading fails.
    """
    try:
        if not os.path.exists(METEOALARM_GEOJSON_PATH):
            logger.warning(
                "MeteoAlarm geocode file missing at %s", METEOALARM_GEOJSON_PATH
            )
            return None

        gdf = gpd.read_file(METEOALARM_GEOJSON_PATH)
        logger.info("Loaded %d MeteoAlarm regions from bundled data", len(gdf))

        # Ensure CRS is EPSG:4326
        if gdf.crs is None or gdf.crs.to_string().upper() != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")
        gdf = _apply_meteoalarm_aliases(gdf, METEOALARM_ALIASES_PATH)
        logger.info("MeteoAlarm geocodes ready (CRS: %s)", gdf.crs)
        return gdf
    except (OSError, DataSourceError, ValueError) as e:
        logger.warning("Could not load MeteoAlarm geocodes: %s", e)
        return None


def geocode_to_polygon(
    geocode_value: str,
    geocode_name: str,
    meteoalarm_gdf: gpd.GeoDataFrame | None = None,
) -> Polygon | None:
    """
    Convert a geocode to a polygon geometry.

    Currently supports EMMA_ID geocodes using MeteoAlarm polygons. Other geocode types are logged
    but not converted to polygons.

    Known unsupported types (will be logged for future analysis):
    - AMOC-AreaCode: Australian weather district codes
    - UGC: Universal Geographic Code (US/Canada zones)
    - SAME: Specific Area Message Encoding (US FIPS codes)
    - Country-specific codes (Japan JMA, China, New Zealand, etc.)

    Uses optimized lookups with early returns to minimize processing time.

    Parameters
    ----------
    geocode_value : str
        The geocode value (e.g., "FR433", "IT003")
    geocode_name : str
        The geocode type (e.g., "EMMA_ID", "AMOC-AreaCode")
    meteoalarm_gdf : GeoDataFrame or None, optional
        GeoDataFrame containing MeteoAlarm geocode boundaries

    Returns
    -------
    Polygon or None
        The polygon geometry for the geocode, or None if not found/supported
    """
    if not geocode_value:
        return None

    # For EMMA_ID, try MeteoAlarm geocodes first (most accurate)
    if meteoalarm_gdf is not None and geocode_name in SUPPORTED_GEOCODES:
        try:
            # MeteoAlarm geocodes may have different field names, try common ones
            # Typically they use "emma_id", "EMMA_ID", "geocode", or similar
            match = meteoalarm_gdf[meteoalarm_gdf["code"] == geocode_value]
            if not match.empty:
                logger.debug(
                    "Matched %s to %s in MeteoAlarm geocodes",
                    geocode_name,
                    geocode_value,
                )
                return match.geometry.iloc[0]
        except (KeyError, IndexError) as e:
            logger.warning("Error matching EMMA_ID in MeteoAlarm geocodes: %s", e)

    # Log unsupported geocode types for future analysis
    else:
        logger.debug(
            "Geocode type %s with value %s not currently supported for polygon conversion",
            geocode_name,
            geocode_value,
        )

    return None


# -------------------------------
# Main async pipeline
# -------------------------------
async def gather_cap_polygons_async(timeout: float = 30.0) -> gpd.GeoDataFrame:
    base_url = "https://severeweather.wmo.int"
    sources_url = f"{base_url}/json/sources.json"

    # Load MeteoAlarm geocodes for EMMA_ID lookups
    meteoalarm_gdf = load_meteoalarm_geocodes()

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENCY, ttl_dns_cache=300)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    async with aiohttp.ClientSession(
        connector=connector, raise_for_status=False
    ) as session:
        sources_data = await _fetch_json(session, sources_url, timeout)
        sources: Iterable[dict] = sources_data.get("sources", [])

        # Pull the “current alerts” list once
        wmo_all = (
            await _fetch_json(session, f"{base_url}/v2/json/wmo_all.json", timeout)
        ).get("items", [])
        # Current alert ids, grouped by the agency the catalog files them under.
        # A feed item counts as current only if its id is one of its own
        # agency's current alerts, so no feed can publish an alert under
        # another agency's catalog entry.
        # The catalog can file an agency's alerts under a different language
        # suffix from its sourceId (de-dwd-de alerts for source de-dwd-en,
        # kz-kazhydromet-ru for kz-kazhydromet-en, ir-irimo-en for ir-irimo-fa),
        # so agencies are keyed without the language suffix.
        current_ids_by_authority: dict[str, set[str]] = {}
        for record in wmo_all:
            record_id = record.get("id")
            # The catalog has carried a non-string (a JSON NaN, read as a float)
            # where a URL was missing; treat any non-string value as missing.
            capURL = record.get("capURL")
            capURL = capURL if isinstance(capURL, str) else ""
            url = record.get("url")
            url = url if isinstance(url, str) else ""
            agency = (capURL or url).split("/")[0]
            if not isinstance(record_id, str) or not record_id or not agency:
                continue
            authority = agency.rsplit("-", 1)[0]
            current_ids_by_authority.setdefault(authority, set()).add(record_id)

        excluded_ids = {
            "co-ungrd-es",
            "mv-ndmc-en",
            "us-noaa-nws-en-marine",
            "us-noaa-nws-en",
            "cn-cma-xx",
            "mo-smg-xx",
        }

        source_feeds: dict[str, list[str]] = {}
        for entry in sources:
            src = entry.get("source", {})
            sid = src.get("sourceId")
            status = src.get("capAlertFeedStatus")
            if not sid or status != "operating":
                continue
            if sid in excluded_ids:
                continue
            if sid.rsplit("-", 1)[0] in current_ids_by_authority:
                feed_url = src.get("capAlertFeed")
                if isinstance(feed_url, str) and feed_url.strip():
                    # Some agencies advertise a separate feed for each language.
                    source_feeds[sid] = [
                        url.strip() for url in feed_url.split(",") if url.strip()
                    ]
                else:
                    logger.warning("No CAP feed URL advertised for %s", sid)

        rows: list[dict[str, str | None]] = []
        geometries: list[Polygon] = []

        async def process_feed(sid: str, feed_urls: list[str]):
            items = []
            for feed_url in feed_urls:
                async with sem:
                    feed_text = await _fetch_text(session, feed_url, timeout)
                if not feed_text:
                    logger.warning(
                        "Could not download CAP feed for %s: %s", sid, feed_url
                    )
                    continue

                feed_bytes = feed_text.encode("utf-8", "ignore")
                items.extend(_rss_item_links_and_guids(feed_bytes))

            # Keep only items that are this agency's current catalog alerts.
            current_ids = current_ids_by_authority[sid.rsplit("-", 1)[0]]
            # Some feeds' guid is only the last segment of the CAP identifier
            # the catalog lists: Trinidad and Tobago's item 874 is catalog id
            # oid:2.49.0.1.780.0.874. Match that whole segment only; a plain
            # substring test also matched fragments like "87" and "780", and
            # fetched hundreds of old CAPs.
            current_ids_by_tail: dict[str, set[str]] = {}
            for current_id in current_ids:
                id_tail = re.split(r"[.:/]", current_id)[-1]
                current_ids_by_tail.setdefault(id_tail, set()).add(current_id)

            # Each link keeps the catalog record(s) its item matched, so the
            # fetched CAP can be checked against them below.
            catalog_ids_by_link: dict[str, set[str]] = {}
            for link, guid in items:
                if not link or not guid:
                    continue
                if guid in current_ids:
                    matched_ids = {guid}
                else:
                    matched_ids = current_ids_by_tail.get(guid, set())
                if matched_ids:
                    catalog_ids_by_link.setdefault(link, set()).update(matched_ids)

            # Fetch all CAP XMLs for this feed concurrently
            async def fetch_and_extract(cap_link: str, catalog_ids: set[str]):
                async with sem:
                    cap_xml = await _fetch_text(session, cap_link, timeout)
                if not cap_xml:
                    return []
                return _extract_polygons_from_cap(
                    cap_xml, sid, cap_link, expected_identifiers=catalog_ids
                )

            tasks = [
                asyncio.create_task(fetch_and_extract(link, catalog_ids))
                for link, catalog_ids in catalog_ids_by_link.items()
            ]
            for coro in asyncio.as_completed(tasks):
                try:
                    poly_entries = await coro
                except (
                    TimeoutError,
                    aiohttp.ClientError,
                    ET.ParseError,
                    HttpError,
                ) as e:
                    logger.warning("Failed extracting CAP polygons from task: %s", e)
                    continue
                for (
                    src_id,
                    event,
                    description,
                    severity,
                    effective,
                    expires,
                    area_desc,
                    poly,
                    cap_link,
                    geocode_name,
                    geocode_value,
                ) in poly_entries:
                    # If no polygon but we have a geocode, try to convert it
                    if poly is None and geocode_name and geocode_value:
                        poly = geocode_to_polygon(
                            geocode_value,
                            geocode_name,
                            meteoalarm_gdf,
                        )

                    # Include all entries that have a polygon geometry
                    # (either from CAP or converted from geocode)
                    if poly is not None:
                        rows.append(
                            {
                                "source_id": src_id,
                                "event": event,
                                "description": description,
                                "severity": severity,
                                "effective": effective,
                                "expires": expires,
                                "area_desc": area_desc,
                                "URL": cap_link,
                                "geocode_name": geocode_name,
                                "geocode_value": geocode_value,
                            }
                        )
                        geometries.append(poly)

        # Kick off all feed tasks

        await asyncio.gather(
            *(process_feed(sid, feed_urls) for sid, feed_urls in source_feeds.items())
        )

        return gpd.GeoDataFrame(
            rows, columns=ALERT_COLUMNS, geometry=geometries, crs="EPSG:4326"
        )


def main() -> None:
    """Download WMO alerts and publish the gridded Zarr store."""
    # Create new directory for processing if it does not exist
    if not os.path.exists(forecast_process_dir):
        os.makedirs(forecast_process_dir)
    else:
        # If it does exist, remove it
        shutil.rmtree(forecast_process_dir)
        os.makedirs(forecast_process_dir)

    if save_type == "Download" and not os.path.exists(historic_path):
        os.makedirs(historic_path)

    logging.basicConfig(
        level=logging.INFO, stream=sys.stdout, format="%(levelname)s: %(message)s"
    )
    wmo_gdf = asyncio.run(gather_cap_polygons_async(timeout=30.0))
    logger.info(
        "Built GeoDataFrame with %d polygons from %d sources.",
        len(wmo_gdf),
        wmo_gdf["source_id"].nunique(),
    )

    # Then save a zarr store the same way NWS alerts does

    # Create a grid of points, using a 0.125 degree spacing
    ys = np.arange(-60, 85, 0.0625)
    xs = np.arange(-180, 180, 0.0625)

    # Create a formatted string to save all the relevant fields in the zarr array.
    # "}{" separates fields and "~" separates alerts, and the API splits on
    # both, so neither may appear inside a field. Alert text does use "~":
    # DWD writes "Minimum temperature: ~ -2 °C", which split one alert into
    # two misaligned ones. Text keeps its meaning with the look-alike tilde
    # operator; in the URL "~" is percent-encoded, which addresses the same
    # resource.
    def grid_field(column: str) -> pd.Series:
        values = wmo_gdf[column].astype(str)
        values = values.str.replace("}{", "} {", regex=False)
        if column == "URL":
            return values.str.replace("~", "%7E", regex=False)
        return values.str.replace("~", ALERT_TEXT_TILDE, regex=False)

    grid_columns = [
        "event",
        "description",
        "area_desc",
        "effective",
        "expires",
        "severity",
        "URL",
        "geocode_name",
        "geocode_value",
    ]
    # One string per alert polygon, not per grid cell: a cell needs only its row numbers.
    alert_strings = grid_field(grid_columns[0])
    for column in grid_columns[1:]:
        alert_strings += "}{" + grid_field(column)
    alert_text = alert_strings.tolist()

    # Combine the formatted strings using "~" as a spacer (escaped inside fields above).
    # Keep one entry per alert as the API shows it: it reads only the first
    # WMO_ALERT_API_FIELDS fields, so entries differing only in their geocodes
    # (e.g. one CAP area per MeteoAlarm region) would be shown as duplicates.
    # The area is not part of the key either: neighbouring areas of one alert
    # often overlap (Canadian area polygons, DWD's polygon and its warn cell),
    # and a cell inside both would list the alert once per area. Their area
    # descriptions are merged instead; the API splits regions on ";".
    def join_unique_alerts(values: Iterable[str]) -> str:
        unique_alerts: dict[tuple[str, ...], tuple[list[str], list[str]]] = {}
        for value in values:
            fields = value.split("}{")
            alert_key = tuple(
                fields[:AREA_DESC_FIELD]
                + fields[AREA_DESC_FIELD + 1 : WMO_ALERT_API_FIELDS]
            )
            if alert_key not in unique_alerts:
                unique_alerts[alert_key] = (fields, [fields[AREA_DESC_FIELD]])
            elif fields[AREA_DESC_FIELD] not in unique_alerts[alert_key][1]:
                unique_alerts[alert_key][1].append(fields[AREA_DESC_FIELD])

        entries = []
        for fields, area_descs in unique_alerts.values():
            fields[AREA_DESC_FIELD] = "; ".join(area_descs)
            entries.append("}{".join(fields))
        return "~".join(entries)

    alert_polygons = gpd.GeoDataFrame(
        {"alert": range(len(wmo_gdf))},
        geometry=wmo_gdf.geometry.values,
        crs="EPSG:4326",
    )

    # Write to zarr
    zarr_store = zarr.storage.LocalStore(forecast_process_dir + "/WMO_Alerts.zarr")
    zarr_array = zarr.create_array(
        store=zarr_store,
        shape=(len(ys), len(xs)),
        dtype=zarr.dtype.VariableLengthUTF8(),
        # The API reads this with zarr-python: tensorstore cannot read
        # variable-length strings.
        chunks=(FINAL_CHUNK_SIZES["ALERTS"],) * 2,
        shards=(FINAL_SHARD_SIZES["ALERTS"],) * 2,
        config={"write_empty_chunks": True},
        overwrite=True,
    )

    # The grid has 13 million points, so match and write one row of shards at a time
    shard_rows = FINAL_SHARD_SIZES["ALERTS"]
    for row in range(0, len(ys), shard_rows):
        rows = slice(row, row + shard_rows)
        lons, lats = np.meshgrid(xs, ys[rows])
        grid_points = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(lons.flatten(), lats.flatten()), crs="EPSG:4326"
        )
        points_in_polygons = gpd.sjoin(
            grid_points, alert_polygons, predicate="within", how="inner"
        )
        alerts_in_cell = points_in_polygons.groupby(level=0)["alert"].agg(tuple)
        # Neighbouring cells mostly have the same alerts, so each combination is
        # joined once and its cells share the one string.
        combined_text = {
            cell_alerts: join_unique_alerts(alert_text[alert] for alert in cell_alerts)
            for cell_alerts in set(alerts_in_cell)
        }
        # Cells without an alert are blank. dtype=object keeps references to the
        # shared strings: pandas' own string type copies them.
        grid_text = (
            pd.Series(
                [combined_text[cell_alerts] for cell_alerts in alerts_in_cell],
                index=alerts_in_cell.index,
                dtype=object,
            )
            .reindex(range(lons.size), fill_value="")
            .to_numpy(dtype=object)
            .reshape(lons.shape)
        )
        zarr_array[rows] = grid_text.astype(VariableLengthUTF8)
    close_store(zarr_store)

    # Publish to S3 or the local publish directory
    forecast_remote = open_remote(
        forecast_path + "/" + ingest_version,
        save_type,
        aws_access_key_id,
        aws_secret_access_key,
    )
    publish_store(
        forecast_process_dir + "/WMO_Alerts.zarr", forecast_remote, "WMO_Alerts.zarr"
    )

    # Clean up
    shutil.rmtree(forecast_process_dir)


if __name__ == "__main__":
    main()
