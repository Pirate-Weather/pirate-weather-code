# %% Read and Process NWS Alerts
# Created on: 2023-01-17

# Import Modules
import logging
import os
import shutil
import tarfile
import time
import xml.etree.ElementTree as ET
import zlib

import geopandas as gp
import numpy as np
import nwswx
import pandas as pd
import requests
import zarr
from zarr.core.dtype import VariableLengthUTF8

from API.constants.shared_const import INGEST_VERSION_STR
from API.ingest_utils import (
    FINAL_CHUNK_SIZES,
    FINAL_SHARD_SIZES,
    close_store,
    configure_zarr_limits,
    open_remote,
    positive_int_env,
    publish_store,
    tune_nofile_limit,
)

# %% Setup paths and parameters
ingestVersion = INGEST_VERSION_STR

wgrib2_path = os.getenv("wgrib2_path", default="/home/ubuntu/wgrib2_build/bin/wgrib2 ")

forecast_process_dir = os.getenv(
    "forecast_process_dir", default="/home/ubuntu/Weather/NWS_Alerts"
)
forecast_process_path = forecast_process_dir + "/NWS_Alerts_Process"
hist_process_path = forecast_process_dir + "/NWS_Alerts_Historic"
tmpDIR = forecast_process_dir + "/Downloads"

forecast_path = os.getenv(
    "forecast_path", default="/home/ubuntu/Weather/Prod/NWS_Alerts"
)
historic_path = os.getenv(
    "historic_path", default="/home/ubuntu/Weather/History/NWS_Alerts"
)


saveType = os.getenv("save_type", default="Download")
aws_access_key_id = os.environ.get("AWS_KEY", "")
aws_secret_access_key = os.environ.get("AWS_SECRET", "")

# Logging
logger = logging.getLogger(__name__)

# Contact the NWS API asks automated clients to send in the User-Agent.
NWS_USERAGENT_ID = "api@alexanderrey.ca"
# /alerts/active normally returns every active alert in one response; this only
# bounds the pagination loop if NWS starts paging it (or keeps returning "next").
NWS_ALERTS_MAX_PAGES = 20
NWS_ACTIVE_ALERTS_URL = "https://api.weather.gov/alerts/active"
# The fields read from each active alert
NWS_ACTIVE_ALERT_COLUMNS = [
    "id",
    "messageType",
    "references",
    "event",
    "headline",
    "description",
    "areaDesc",
    "severity",
    "sent",
    "effective",
    "expires",
]
NWS_DOWNLOAD_RETRIES = positive_int_env("nws_download_retries", 3)
NWS_RETRY_SLEEP_SECONDS = positive_int_env("nws_retry_sleep_seconds", 10)
# (connect, read) timeouts for the shapefile and the active list
NWS_REQUEST_TIMEOUT_SECONDS = (10, 60)
# The per-alert .cap lookups only add text to alerts the shapefile already has, so
# they are not retried, and all of them together may take this long: a run comes
# every 10 minutes. Usually ~40 alerts need one, at ~0.5 s each (2026-12-28).
NWS_CAP_TIMEOUT_SECONDS = 10
NWS_CAP_BUDGET_SECONDS = 120
# What the API shows for an NWS alert, apart from its onset time. Messages that
# agree on all of these look identical to a user (see the collapse step below).
NWS_ALERT_DISPLAY_KEY = ["event", "description", "areaDesc", "EXPIRATION", "severity"]
# Stands in for "|" (the grid-cell alert separator) in alert text: U+00A6,
# BROKEN BAR, which reads the same in a table.
ALERT_TEXT_BAR = "\u00a6"
# (field, stand-in) pairs, applied in order to fields that are missing or blank.
# The upper-case stand-ins come from the shapefile. Its EXPIRATION is the CAP
# <expires> time, and a message without <effective> is effective when sent.
NWS_ALERT_STAND_INS = [
    ("event", "PROD_TYPE"),
    ("description", "headline"),
    ("description", "event"),
    ("areaDesc", "WFO"),
    ("severity", "SIG"),
    ("sent", "ISSUANCE"),
    ("effective", "sent"),
    ("EXPIRATION", "expires"),
]


def with_retries(action, description):
    """Run ``action()``, retrying failed requests and cut-off or damaged files.

    Raises after ``NWS_DOWNLOAD_RETRIES`` attempts: without the shapefile or the
    active list there is nothing valid to publish, and the last map stays up.
    """
    for attempt in range(1, NWS_DOWNLOAD_RETRIES + 1):
        try:
            return action()
        # OSError includes requests.RequestException and a bad gzip header. A
        # gzip file that stops early raises EOFError.
        except (OSError, EOFError, tarfile.TarError, zlib.error) as exc:
            if attempt == NWS_DOWNLOAD_RETRIES:
                raise RuntimeError(
                    f"NWS {description} download failed after {attempt} attempts"
                ) from exc
            sleep_s = NWS_RETRY_SLEEP_SECONDS * attempt
            logger.warning(
                "NWS %s download attempt %d/%d failed (%s). Retrying in %ss",
                description,
                attempt,
                NWS_DOWNLOAD_RETRIES,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)


def main() -> None:
    """Download NWS alerts and write the alerts zarr grid."""
    zarr_store_workers = positive_int_env("zarr_store_workers", 2)
    zarr_async_concurrency = positive_int_env("zarr_async_concurrency", 2)

    tune_nofile_limit()
    zarr_store_workers, zarr_async_concurrency = configure_zarr_limits(
        zarr_store_workers, zarr_async_concurrency
    )
    logging.basicConfig(level=logging.INFO)

    # Create new directory for processing if it does not exist
    if not os.path.exists(forecast_process_dir):
        os.makedirs(forecast_process_dir)
    else:
        # If it does exist, remove it
        shutil.rmtree(forecast_process_dir)
        os.makedirs(forecast_process_dir)

    if not os.path.exists(tmpDIR):
        os.makedirs(tmpDIR)

    if saveType == "Download" and not os.path.exists(historic_path):
        os.makedirs(historic_path)

    # %% Download watch warning kml
    warningURL = (
        "https://tgftp.nws.noaa.gov/SL.us008001/DF.sha/DC.cap/DS.WWA/current_all.tar.gz"
    )

    def get_shapefile():
        r = requests.get(
            warningURL, allow_redirects=True, timeout=NWS_REQUEST_TIMEOUT_SECONDS
        )
        r.raise_for_status()

        # Save to file in tmpDIR
        savePath = os.path.join(forecast_process_dir, "current_all.tar.gz")
        with open(savePath, "wb") as f:
            f.write(r.content)

        # Unpacked as part of the attempt, because that shows a cut-off file
        with tarfile.open(savePath, "r:gz") as tar:
            # Python 3.14 changes default extract behavior; be explicit and keep compatibility.
            try:
                tar.extractall(path=forecast_process_dir, filter="data")
            except TypeError:
                tar.extractall(path=forecast_process_dir)

    with_retries(get_shapefile, "shapefile")

    # %% Read in KMZ using geopandas
    nws_alert_gdf = gp.read_file(os.path.join(forecast_process_dir, "current_all.shp"))
    # The US and its waters always have alerts, so this is a fault at NWS. The API
    # drops expired alerts itself, so the last map is better than an empty one.
    if nws_alert_gdf.empty:
        raise RuntimeError("NWS shapefile has no alerts; keeping the published map")

    # Active alerts. Not fetched with nwswx.WxAPI, which cannot set a timeout.
    def get_active_alerts(url):
        result = requests.get(
            url,
            headers={
                "Accept": nwswx.formats.JSONLD,
                "User-Agent": f"nwswx [{NWS_USERAGENT_ID}]",
            },
            timeout=NWS_REQUEST_TIMEOUT_SECONDS,
        )
        result.raise_for_status()
        return result.json()

    alertsIN = with_retries(
        lambda: get_active_alerts(NWS_ACTIVE_ALERTS_URL), "active alerts"
    )

    nws_alerts = alertsIN["@graph"]

    # Follow any "pagination.next" links in the same JSON-LD format, whose
    # records are under "@graph". (A request without the Accept header returns
    # GeoJSON, with the fields nested under "features[].properties".) Cursor
    # pages can keep linking to an empty page, so stop on one.
    n_pages = 1
    next_url = alertsIN.get("pagination", {}).get("next")
    while next_url:
        if n_pages >= NWS_ALERTS_MAX_PAGES:
            # Alerts on unread pages still reach the grid via the shapefile
            # and the per-alert .cap fallback below.
            logger.warning(
                "NWS active alerts: stopped after %d pages (%d records); not read: %s",
                n_pages,
                len(nws_alerts),
                next_url,
            )
            break
        alertsIN = with_retries(
            lambda url=next_url: get_active_alerts(url), "active alerts"
        )
        n_pages += 1
        if not alertsIN["@graph"]:
            break
        nws_alerts.extend(alertsIN["@graph"])
        next_url = alertsIN.get("pagination", {}).get("next")
    logger.info(
        "NWS active alerts: %d records from %d page(s)", len(nws_alerts), n_pages
    )
    # Naming the columns creates the ones no record has: an optional field that
    # every active alert leaves out, or all of them if the list is empty (every
    # alert then takes its text from the .cap lookup or the shapefile below).
    nws_alert_df = pd.DataFrame(
        nws_alerts, columns=NWS_ACTIVE_ALERT_COLUMNS, dtype=object
    )

    nws_alert_df["CAP_ID"] = nws_alert_df["id"]
    nws_alert_df = nws_alert_df.drop_duplicates(subset="CAP_ID")

    # Drop superseded messages. An update or correction (e.g. a CCA) lists the
    # messages it replaces in "references", but NWS can keep both active, and
    # each would otherwise be shown as its own alert (issue 698). Shapefile rows
    # for a superseded CAP_ID must go too, or the .cap fallback below would
    # fetch the old message and add it back.
    #
    # The shapefile is fetched before the active list and is regenerated on its
    # own cadence, so a new update can be listed as active before it has any
    # shapefile polygons. Dropping the old message then would leave its area
    # without an alert until the next run, so it is only dropped once a message
    # replacing it has polygons, or when that message is a cancellation (which
    # should remove the coverage).
    shapefile_cap_ids = set(nws_alert_gdf["CAP_ID"])
    superseded_cap_ids = set()
    awaiting_geometry_cap_ids = set()
    for cap_id, message_type, references in zip(
        nws_alert_df["CAP_ID"],
        nws_alert_df["messageType"],
        nws_alert_df["references"],
        strict=True,
    ):
        if not isinstance(references, list):
            continue
        referenced_cap_ids = {reference["identifier"] for reference in references}
        if cap_id in shapefile_cap_ids or message_type == "Cancel":
            superseded_cap_ids |= referenced_cap_ids
        else:
            awaiting_geometry_cap_ids |= referenced_cap_ids
    kept_for_now = (awaiting_geometry_cap_ids - superseded_cap_ids) & shapefile_cap_ids
    n_superseded = nws_alert_df["CAP_ID"].isin(superseded_cap_ids).sum()
    nws_alert_df = nws_alert_df[~nws_alert_df["CAP_ID"].isin(superseded_cap_ids)]
    nws_alert_gdf = nws_alert_gdf[~nws_alert_gdf["CAP_ID"].isin(superseded_cap_ids)]
    logger.info(
        "NWS alerts: dropped %d superseded messages; kept %d whose update has no "
        "shapefile polygons yet",
        n_superseded,
        len(kept_for_now),
    )

    # Merge where available
    nws_alert_merged = nws_alert_gdf.merge(nws_alert_df, how="left", on="CAP_ID")

    ns = {"ns": "urn:oasis:names:tc:emergency:cap:1.2"}

    # Call the NWS API for alerts that are in the shapefile but not in the active
    # list (no "id" after the merge). Not decided by the text fields: CAP makes
    # <headline> and <description> optional, so an active alert can lack them.
    cap_ids = nws_alert_merged.loc[nws_alert_merged["id"].isna(), "CAP_ID"].unique()
    cap_deadline = time.monotonic() + NWS_CAP_BUDGET_SECONDS
    for n_read, cap_id in enumerate(cap_ids):
        if time.monotonic() >= cap_deadline:
            logger.warning(
                "NWS alerts: CAP lookups stopped after %d s; using shapefile fields "
                "only for %d of %d alerts",
                NWS_CAP_BUDGET_SECONDS,
                len(cap_ids) - n_read,
                len(cap_ids),
            )
            break
        try:
            response = requests.get(
                "https://api.weather.gov/alerts/" + cap_id + ".cap",
                timeout=NWS_CAP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            root = ET.fromstring(response.content)
        except (requests.RequestException, ET.ParseError) as exc:
            logger.warning(
                "NWS alert %s: using shapefile fields only, CAP not read: %s",
                cap_id,
                exc,
            )
            continue

        # An alert has one shapefile row per polygon
        rows = nws_alert_merged["CAP_ID"] == cap_id
        nws_alert_merged.loc[rows, "sent"] = root.findtext("ns:sent", namespaces=ns)
        nws_alert_merged.loc[rows, "areaDesc"] = root.findtext(
            ".//ns:area/ns:areaDesc", namespaces=ns
        )
        for column in (
            "headline",
            "event",
            "description",
            "severity",
            "effective",
            "expires",
        ):
            nws_alert_merged.loc[rows, column] = root.findtext(
                f".//ns:info/ns:{column}", namespaces=ns
            )

    # An alert with a missing field is still shown, with the best stand-in
    for column, stand_in in NWS_ALERT_STAND_INS:
        values = nws_alert_merged[column].astype(object)
        is_blank = values.fillna("").astype(str).str.strip() == ""
        nws_alert_merged[column] = values.mask(is_blank, nws_alert_merged[stand_in])

    # Prepare the per-cell collapse of messages that look the same to a user
    # (done after the spatial join below). Times are parsed and the display text
    # numbered here, per shapefile row, so the collapse over the much larger
    # joined table sorts and compares integers rather than long descriptions.
    for time_column in ("sent", "effective"):
        nws_alert_merged[time_column + "_utc"] = pd.to_datetime(
            nws_alert_merged[time_column], utc=True, errors="coerce", format="ISO8601"
        )
    # The API leaves out an alert when it cannot read its onset or expiry time
    expiration_utc = pd.to_datetime(
        nws_alert_merged["EXPIRATION"], utc=True, errors="coerce", format="ISO8601"
    )
    unreadable_time = nws_alert_merged["effective_utc"].isna() | expiration_utc.isna()
    for alert in (
        nws_alert_merged[unreadable_time].drop_duplicates("CAP_ID").itertuples()
    ):
        logger.warning(
            "NWS alert %s (%s) will not be shown: effective time %r, expiration %r",
            alert.CAP_ID,
            alert.event,
            alert.effective,
            alert.EXPIRATION,
        )
    nws_alert_merged["display_id"] = nws_alert_merged.groupby(
        NWS_ALERT_DISPLAY_KEY, dropna=False, sort=False
    ).ngroup()

    # The text the API reads for each alert, built once per alert. Heavy winter
    # weather puts alerts on ~900,000 grid cells, and a copy of the text in every
    # cell took 9.8 GiB (evicted three times on 2026-12-23).
    nws_alert_merged = nws_alert_merged.reset_index(drop=True)

    # "}{" separates fields and "|" separates alerts, and the API splits on both,
    # so neither may appear inside a field.
    def grid_field(column: str) -> pd.Series:
        values = nws_alert_merged[column].fillna("").astype(str)
        values = values.str.replace("}{", "} {", regex=False)
        return values.str.replace("|", ALERT_TEXT_BAR, regex=False)

    alert_text = grid_field("event")
    for column in (
        "description",
        "areaDesc",
        "effective",
        "EXPIRATION",
        "severity",
        "URL",
    ):
        alert_text = alert_text + "}{" + grid_field(column)
    alert_text = alert_text.tolist()

    # Convert to geodataframe. Only the geometry goes into the join: its rows point
    # back at the alerts, so no alert field is repeated per cell.
    nws_alert_merged_gdf = gp.GeoDataFrame(
        nws_alert_merged[["geometry"]], geometry="geometry"
    )

    # %% Create grid of points
    xs = np.arange(-127, -65, 0.025)
    ys = np.arange(24, 50, 0.025)

    lons, lats = np.meshgrid(xs, ys)

    # Create GeoSeries of Points
    gridPointsSeries = gp.GeoDataFrame(
        geometry=gp.points_from_xy(lons.flatten(), lats.flatten()), crs="EPSG:4326"
    )
    gridPointsSeries["INDEX"] = gridPointsSeries.index
    points_in_polygons = gp.sjoin(
        gridPointsSeries, nws_alert_merged_gdf, predicate="within", how="inner"
    )
    points_in_polygons = (
        points_in_polygons[["INDEX", "index_right"]]
        .rename(columns={"index_right": "alert"})
        .reset_index(drop=True)
    )

    # Collapse messages that look the same to a user. Offices resend products
    # ("RESENT", a new CAP_ID with the same text), and separate VTEC events can
    # carry identical text; either way the API would show the same alert twice.
    # In each grid cell keep the most recently sent message (then the latest
    # effective time), so a correction wins over the message it corrects. This
    # is per cell, not per message: a newer message with the same text can cover
    # different polygons, and cells only the older one covers keep its alert.
    newest_first = points_in_polygons.join(
        nws_alert_merged[["display_id", "sent_utc", "effective_utc"]], on="alert"
    ).sort_values(["sent_utc", "effective_utc"], ascending=False, na_position="last")
    repeated_in_cell = newest_first.duplicated(subset=["INDEX", "display_id"])
    n_joined = len(points_in_polygons)
    # sort_index restores the join order, which the cell strings below keep.
    points_in_polygons = points_in_polygons[~repeated_in_cell.sort_index().to_numpy()]
    logger.info(
        "NWS alerts: collapsed %d of %d grid-cell entries that repeat another "
        "alert's text",
        n_joined - len(points_in_polygons),
        n_joined,
    )

    # Combine each cell's alerts using "|" as a separator. Drop exact repeats
    # (dict.fromkeys keeps the first, in order): the API rebuilds the alert URI
    # from the request location, so repeated entries would be identical alerts.
    # Neighbouring cells mostly have the same alerts, so each combination is
    # joined once and its cells share the one string.
    alerts_in_cell = points_in_polygons.groupby("INDEX")["alert"].agg(tuple)
    combined_text = {
        cell_alerts: "|".join(dict.fromkeys(alert_text[alert] for alert in cell_alerts))
        for cell_alerts in set(alerts_in_cell)
    }

    # Every grid cell, in grid order; cells without an alert are blank. dtype=object
    # keeps references to the shared strings: pandas' own string type copies them.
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

    # Write to zarr
    zarr_store = zarr.storage.LocalStore(forecast_process_dir + "/NWS_Alerts.zarr")
    zarr_array = zarr.create_array(
        store=zarr_store,
        shape=grid_text.shape,
        dtype=zarr.dtype.VariableLengthUTF8(),
        # The API reads this with zarr-python: tensorstore cannot read
        # variable-length strings.
        chunks=(FINAL_CHUNK_SIZES["ALERTS"],) * 2,
        shards=(FINAL_SHARD_SIZES["ALERTS"],) * 2,
        config={"write_empty_chunks": True},
        overwrite=True,
    )
    # The write needs a real copy of each cell's text, so do one row of shards at a time
    shard_rows = FINAL_SHARD_SIZES["ALERTS"]
    for row in range(0, grid_text.shape[0], shard_rows):
        rows = slice(row, row + shard_rows)
        zarr_array[rows] = grid_text[rows].astype(VariableLengthUTF8)
    close_store(zarr_store)

    # Publish to S3 or the local publish directory
    forecast_remote = open_remote(
        forecast_path + "/" + ingestVersion,
        saveType,
        aws_access_key_id,
        aws_secret_access_key,
    )
    publish_store(
        forecast_process_dir + "/NWS_Alerts.zarr", forecast_remote, "NWS_Alerts.zarr"
    )

    # Clean up
    shutil.rmtree(forecast_process_dir)


if __name__ == "__main__":
    main()
