"""Collect the state of every model for the public status page.

Every few minutes this writes two small JSON files the static page reads:

- ``status.json``: what each model, alert feed and API stack is doing now;
- ``history.json``: when each one changed state over the last 7 days.

A model is judged by its data first: the published run
(``<MODEL>.current.json``) against when the next one should have been published
(``PUBLISH_SCHEDULE_HOURS``, which also drives ``flags.nextUpdate``). Only an
overdue model is explained, from the provider's own file listing and from the
ingest's Kubernetes Jobs. A failed attempt that a retry fixes in time is
therefore not an outage, and a late provider is not reported as our failure.

The output is public. Reasons come from the fixed ``REASONS`` below: exception
text, pod names, paths and URLs go to this process's own log at most.

Run it with ``python -m API.model_status`` (once; a CronJob repeats it).
"""

from __future__ import annotations

import calendar
import http.client
import json
import logging
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote
from xml.etree import ElementTree

import obstore

from API.constants.shared_const import PUBLISH_SCHEDULE_HOURS
from API.store_sync import open_remote

logger = logging.getLogger(__name__)

HOUR = 3600
HISTORY_SECONDS = 7 * 24 * HOUR
# A longer gap between two collections is shown as "no data", not as the last state
COLLECTION_GAP_SECONDS = 20 * 60
# How long an API stack may take to copy a newly published run
STACK_SYNC_SECONDS = 30 * 60
HTTP_TIMEOUT_SECONDS = 20
MAX_RESPONSE_BYTES = 8_000_000
USER_AGENT = "model-status/1.0"
# Newer cycles than the published one to look for at the provider, newest first
MAX_PROBED_CYCLES = 8

REASONS = {
    "on_schedule": "Up to date.",
    "processing": "A new run is being processed.",
    "retrying": "Up to date. The latest attempt failed and will be retried.",
    "provider_late": "The provider hasn't posted its next run yet.",
    "provider_incomplete": "The provider's next run is missing files.",
    "waiting": "The provider posted this run late. It waits for the next scheduled start.",
    "processing_late": "The update is late and is being processed now.",
    "not_picked_up": "A new run is available but hasn't been processed yet.",
    "out_of_memory": "Processing ran out of memory.",
    "timed_out": "Processing took too long and was stopped.",
    "download_failed": "The run's files couldn't be downloaded.",
    "ingest_error": "Processing stopped with an error.",
    "overdue": "The next update is overdue.",
    "paused": "Updates are paused.",
    "no_published_run": "The published run couldn't be read.",
    "api_ok": "Responding normally.",
    "api_stale": "Responding, but serving older model runs than the newest published.",
    "api_unchecked": "Responding, but the age of its data couldn't be checked.",
    "api_down": "Not responding.",
}
PROVIDER = "provider"
PIRATE_WEATHER = "pirate_weather"
INVESTIGATING = "investigating"

# A failed ingest whose last output looks like this couldn't get the run's files. It
# doesn't say why: a file can be missing at the provider, or our download can have
# failed. Only a successful check of the provider's own listing blames the provider.
DOWNLOAD_FAILURE = re.compile(
    r"Expected \d+ .*but got \d+|is not posted|download is missing or empty"
    r"|ConnectionError|ConnectionReset|HTTPError|Timeout|RemoteDisconnected"
)


# %% Provider listings: is a run posted, is it whole, and since when


@dataclass(frozen=True)
class Upstream:
    """One run at the provider. ``posted`` is when its last needed file appeared."""

    run: float
    complete: bool
    posted: float


def http_get(url: str, *, method: str = "GET", headers: dict | None = None, **kwargs):
    """Fetch ``url`` with a timeout and a size cap; returns ``(headers, body)``.

    Raises OSError if the server can't be read, or ValueError if it sends too much.
    """
    request = urllib.request.Request(
        url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    try:
        with urllib.request.urlopen(
            request, timeout=HTTP_TIMEOUT_SECONDS, **kwargs
        ) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError(f"Response larger than {MAX_RESPONSE_BYTES} bytes")
            return response.headers, body
    except http.client.HTTPException as err:
        # A reply cut short (IncompleteRead) is not an OSError, as every other
        # connection failure is
        raise OSError(f"Broken reply from {url}: {err!r}") from err


def s3_files(
    bucket: str,
    prefix: str,
    names: Iterable[str],
    host: str = "s3.amazonaws.com",
) -> Callable[[datetime], Upstream | None]:
    """A run on a public bucket: ``prefix`` is listed once and every one of
    ``names`` must be there. The last name decides whether the run is posted, so a
    run with a hole in the middle comes back as incomplete rather than absent."""
    names = tuple(names)

    def probe(run: datetime) -> Upstream | None:
        url = (
            f"https://{bucket}.{host}/?list-type=2&prefix={quote(run.strftime(prefix))}"
        )
        _, body = http_get(url)
        posted = {}
        listing = ElementTree.fromstring(body)
        if not listing.tag.endswith("ListBucketResult"):
            raise ValueError(f"{bucket} did not return a listing")
        for item in listing.findall("{*}Contents"):
            if int(item.findtext("{*}Size", "0")) > 0:
                posted[item.findtext("{*}Key")] = datetime.fromisoformat(
                    item.findtext("{*}LastModified")
                ).timestamp()
        if listing.findtext("{*}IsTruncated") == "true":
            raise ValueError(f"{bucket} listing for {run} is truncated")
        needed = [run.strftime(name) for name in names]
        if needed[-1] not in posted:
            return None
        return Upstream(
            run.timestamp(),
            all(name in posted for name in needed),
            max(posted[name] for name in needed if name in posted),
        )

    return probe


def http_files(*urls: str) -> Callable[[datetime], Upstream | None]:
    """A run on a plain file server: every URL must exist and not be empty."""

    def probe(run: datetime) -> Upstream | None:
        posted = []
        for url in urls:
            try:
                headers, _ = http_get(run.strftime(url), method="HEAD")
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    return None
                raise
            # FMI answers 200 with an empty file for a run that does not exist
            if int(headers.get("Content-Length") or 0) == 0:
                return None
            posted.append(parsedate_to_datetime(headers["Last-Modified"]).timestamp())
        return Upstream(run.timestamp(), True, max(posted))

    return probe


def mosmix_probe(run: datetime) -> Upstream | None:
    """DWD names each hourly issue, with its date, in one directory page."""
    url = (
        "https://opendata.dwd.de/weather/local_forecasts/mos/MOSMIX_S/all_stations/kml/"
    )
    _, body = http_get(url)
    page = body.decode()
    if "MOSMIX_S_" not in page:
        raise ValueError("The MOSMIX directory lists no files")
    name = run.strftime("MOSMIX_S_%Y%m%d%H_240.kmz")
    date = re.search(rf"{name}</a>\s+(\d+-\w+-\d+ \d\d:\d\d:\d\d)", page)
    if date is None:
        return None
    posted = datetime.strptime(date[1], "%d-%b-%Y %H:%M:%S").replace(tzinfo=UTC)
    return Upstream(run.timestamp(), True, posted.timestamp())


HRRR = "hrrr.%Y%m%d/conus/hrrr.t%Hz."
RRFS = "rrfs.%Y%m%d/%H/rrfs.t%Hz.2dfld."
MSC = "https://dd.weather.gc.ca/%Y%m%d/WXO-DD"
MSC_FILE = "%Y%m%dT%HZ_MSC_"
RDAQA_FILE = f"{MSC}/model_rdaqa/10km/%H/{MSC_FILE}RDAQA-Prelim_"
ECMWF_HOST = "s3.eu-central-1.amazonaws.com"


def grib_and_index(prefix: str, leads: Iterable[int], suffix: str) -> list[str]:
    """The GRIB2 and ``.idx`` names of each lead, last lead last."""
    return [
        f"{prefix}{lead:0{3 if 'pgrb2' in prefix or '2dfld' in prefix else 2}d}{suffix}{end}"
        for lead in leads
        for end in ("", ".idx")
    ]


def nbm_probe(run: datetime) -> Upstream | None:
    """NBM's last CONUS lead falls on a different hour (190-195) each cycle."""
    prefix = "blend.%Y%m%d/%H/core/blend.t%Hz.core.f"
    for lead in range(195, 189, -1):
        name = f"{prefix}{lead}.co.grib2"
        found = s3_files("noaa-nbm-grib2-pds", name, [name, f"{name}.idx"])(run)
        if found:
            return found
    return None


# %% What is tracked


@dataclass(frozen=True)
class Model:
    """One row of the page.

    ``schedule`` is (cycle interval, hours from a run to its publish), as in
    ``PUBLISH_SCHEDULE_HOURS``. ``margin_hours`` is how long past that the
    page waits before calling the next run late.
    """

    key: str  # the published store: <key>.current.json
    name: str
    detail: str
    provider: str
    group: str
    job: str | None  # CronJob, ingest-<job>
    schedule: tuple[float, float]
    probe: Callable[[datetime], Upstream | None] | None = None
    margin_hours: float = 1
    source: str | None = None  # flags.sourceTimes name, for the API check


# flags.sourceTimes spells these differently from flags.sources and the schedule
# (_SOURCE_TIME_KEYS in API/forecast_sources.py)
SOURCE_TIME_NAMES = {"hrrrsubh": "hrrr_subh", "rrfssubh": "rrfs_subh"}


def scheduled(source: str) -> dict:
    return {
        "schedule": PUBLISH_SCHEDULE_HOURS[source],
        "source": SOURCE_TIME_NAMES.get(source, source),
    }


NORTH_AMERICA = "North America"
GLOBAL = "Global"
ANALYSIS = "Current conditions"
AIR = "Air quality"
ALERTS = "Alerts and radar"
EXPERIMENTAL = "Experimental"

MODELS = (
    Model(
        "HRRR",
        "HRRR",
        "Hourly, 0–18 h",
        "NOAA",
        NORTH_AMERICA,
        "hrrr",
        **scheduled("hrrr_0-18"),
        probe=s3_files(
            "noaa-hrrr-bdp-pds",
            HRRR + "wrfsfcf",
            grib_and_index(HRRR + "wrfsfcf", range(1, 19), ".grib2"),
        ),
    ),
    Model(
        "SubH",
        "HRRR 15-minute",
        "Next few hours",
        "NOAA",
        NORTH_AMERICA,
        "subh",
        **scheduled("hrrrsubh"),
        probe=s3_files(
            "noaa-hrrr-bdp-pds",
            HRRR + "wrfsubhf",
            grib_and_index(HRRR + "wrfsubhf", range(1, 7), ".grib2"),
        ),
    ),
    Model(
        "HRRR_6H",
        "HRRR extended",
        "18–48 h",
        "NOAA",
        NORTH_AMERICA,
        "hrrr6h",
        **scheduled("hrrr_18-48"),
        probe=s3_files(
            "noaa-hrrr-bdp-pds",
            HRRR + "wrfsfcf",
            grib_and_index(HRRR + "wrfsfcf", range(18, 49), ".grib2"),
        ),
    ),
    Model(
        "NBM",
        "NBM",
        "Blend of models",
        "NOAA",
        NORTH_AMERICA,
        "nbm",
        **scheduled("nbm"),
        margin_hours=1.5,  # a cycle posted after :58 is taken an hour later
        # Leads past 36 h fall on different hours each cycle; one of these always
        # exists and is among the last posted (NBM_LATEST_CHECK_HOURS)
        probe=nbm_probe,
    ),
    Model(
        "HRDPS",
        "HRDPS",
        "High resolution, 0–48 h",
        "Environment Canada",
        NORTH_AMERICA,
        "hrdps",
        **scheduled("hrdps"),
        probe=http_files(
            f"{MSC}/model_hrdps/continental/2.5km/%H/048/{MSC_FILE}HRDPS_TMP_AGL-2m_RLatLon0.0225_PT048H.grib2"
        ),
    ),
    Model(
        "REPS",
        "REPS",
        "Regional ensemble, 0–72 h",
        "Environment Canada",
        NORTH_AMERICA,
        "reps",
        **scheduled("reps"),
        probe=http_files(
            f"{MSC}/ensemble/reps/10km/grib2/%H/072/{MSC_FILE}REPS_APCP_SFC_RLatLon0.09x0.09_PT072H.grib2"
        ),
    ),
    Model(
        "GFS",
        "GFS",
        "Global forecast",
        "NOAA",
        GLOBAL,
        "gfs",
        **scheduled("gfs"),
        probe=s3_files(
            "noaa-gfs-bdp-pds",
            "gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.0p25.f",
            grib_and_index(
                "gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.0p25.f",
                [*range(1, 121), *range(123, 241, 3)],
                "",
            ),
        ),
    ),
    Model(
        "GEFS",
        "GEFS",
        "Global ensemble",
        "NOAA",
        GLOBAL,
        "gefs",
        **scheduled("gefs"),
        probe=s3_files(
            "noaa-gefs-pds",
            "gefs.%Y%m%d/%H/atmos/pgrb2sp25/geavg.t%Hz.pgrb2s.0p25.f",
            grib_and_index(
                "gefs.%Y%m%d/%H/atmos/pgrb2sp25/geavg.t%Hz.pgrb2s.0p25.f",
                range(3, 241, 3),
                "",
            ),
        ),
    ),
    Model(
        "ECMWF",
        "ECMWF IFS",
        "Global forecast and ensemble",
        "ECMWF",
        GLOBAL,
        "ecmwf",
        **scheduled("ecmwf_ifs"),
        # Takes about an hour, and up to 4 h with retries
        margin_hours=2,
        probe=s3_files(
            "ecmwf-forecasts",
            "%Y%m%d/%Hz/ifs/0p1/enfo/%Y%m%d%H0000-240h-enfo-ef-sfc",
            ["%Y%m%d/%Hz/ifs/0p1/enfo/%Y%m%d%H0000-240h-enfo-ef-sfc.grib2"],
            ECMWF_HOST,
        ),
    ),
    Model(
        "ECMWF_AIFS",
        "ECMWF AIFS",
        "AI forecast",
        "ECMWF",
        GLOBAL,
        "ecmwf-aifs",
        **scheduled("ecmwf_aifs"),
        probe=s3_files(
            "ecmwf-forecasts",
            "%Y%m%d/%Hz/aifs-single/0p25/oper/%Y%m%d%H0000-240h-oper-fc",
            ["%Y%m%d/%Hz/aifs-single/0p25/oper/%Y%m%d%H0000-240h-oper-fc.grib2"],
            ECMWF_HOST,
        ),
    ),
    Model(
        "GDPS",
        "GDPS",
        "Global forecast",
        "Environment Canada",
        GLOBAL,
        "gdps",
        **scheduled("gdps"),
        probe=http_files(
            f"{MSC}/model_gdps/15km/%H/240/{MSC_FILE}GDPS_AirTemp_AGL-2m_LatLon0.15_PT240H.grib2"
        ),
    ),
    Model(
        "GEPS",
        "GEPS",
        "Global ensemble",
        "Environment Canada",
        GLOBAL,
        "geps",
        **scheduled("geps"),
        probe=http_files(
            f"{MSC}/ensemble/geps/grib2/raw/%H/240/CMC_geps-raw_AFRAIN_SFC_0_latlon0p5x0p5_%Y%m%d%H_P240_allmbrs.grib2"
        ),
    ),
    # Both are ingested from NOMADS as soon as they appear there. The AWS copies
    # come hours later and NOMADS limits requests per address, which the ingests
    # need, so the provider is not checked: late means "under investigation".
    Model(
        "AIGFS",
        "AIGFS",
        "AI forecast",
        "NOAA",
        GLOBAL,
        "aigfs",
        **scheduled("aigfs"),
    ),
    Model(
        "AIGEFS",
        "AIGEFS",
        "AI ensemble",
        "NOAA",
        GLOBAL,
        "aigefs",
        **scheduled("aigefs"),
    ),
    Model(
        "CFS",
        "CFS",
        "Seasonal, for dates past 10 days",
        "NOAA",
        GLOBAL,
        "cfs",
        **scheduled("cfs"),
        margin_hours=3.5,  # a late cycle is picked up by the 15:30 job
        probe=s3_files(
            "noaa-cfs-pds",
            "cfs.%Y%m%d/%H/time_grib_01/tmp2m.01",
            [
                "cfs.%Y%m%d/%H/time_grib_01/tmp2m.01.%Y%m%d%H.daily.grb2",
                "cfs.%Y%m%d/%H/time_grib_01/tmp2m.01.%Y%m%d%H.daily.grb2.idx",
            ],
        ),
    ),
    Model(
        "RTMA_RU",
        "RTMA-RU",
        "Every 15 minutes",
        "NOAA",
        ANALYSIS,
        "rtma-ru",
        **scheduled("rtma_ru"),
        probe=s3_files(
            "noaa-rtma-pds",
            "rtma2p5_ru.%Y%m%d/rtma2p5_ru.t%H%Mz.2dvaranl_ndfd",
            ["rtma2p5_ru.%Y%m%d/rtma2p5_ru.t%H%Mz.2dvaranl_ndfd.grb2"],
        ),
    ),
    Model(
        "URMA_Hist",
        "URMA",
        "Recent history",
        "NOAA",
        ANALYSIS,
        "urma",
        # Not a forecast source, so not in PUBLISH_SCHEDULE_HOURS. NOAA posts each
        # hour ~7 h later (2026-12-22: 18Z at 00:57, 19Z published at 02:29).
        schedule=(1, 7.5),
        probe=s3_files(
            "noaa-urma-pds",
            "urma2p5.%Y%m%d/urma2p5.t%Hz.2dvaranl",
            ["urma2p5.%Y%m%d/urma2p5.t%Hz.2dvaranl_ndfd.grb2_wexp"],
        ),
    ),
    Model(
        "DWD_MOSMIX",
        "MOSMIX",
        "Station forecasts",
        "DWD",
        ANALYSIS,
        "dwd-mosmix",
        **scheduled("dwd_mosmix"),
        probe=mosmix_probe,
    ),
    Model(
        "RAQDPS",
        "RAQDPS",
        "Regional forecast",
        "Environment Canada",
        AIR,
        "raqdps",
        **scheduled("raqdps"),
        probe=http_files(
            f"{MSC}/model_raqdps/10km/grib2/%H/072/{MSC_FILE}RAQDPS_O3_Sfc_RLatLon0.09_PT072H.grib2"
        ),
    ),
    Model(
        "RDAQA",
        "RDAQA",
        "Hourly analysis",
        "Environment Canada",
        AIR,
        "rdaqa",
        **scheduled("rdaqa"),
        probe=http_files(
            *(
                f"{RDAQA_FILE}{pollutant}_Sfc_RLatLon0.09_PT0H.grib2"
                for pollutant in ("NO2", "NO", "O3", "PM10", "PM2.5", "SO2")
            )
        ),
    ),
    Model(
        "SILAM",
        "SILAM",
        "Global forecast",
        "FMI",
        AIR,
        "silam",
        **scheduled("silam"),
        margin_hours=6,  # some days it is posted late and picked up at 19:00
        probe=http_files(
            "https://thredds.silam.fmi.fi/thredds/fileServer/silam_glob_v6_1_sfc/files/SILAM-AQ-sfc-glob_v6_1_%Y%m%d%H.nc4"
        ),
    ),
    # Alert stores carry no run time: the time of the last refresh stands in for it.
    Model(
        "NWS_Alerts",
        "US alerts",
        "National Weather Service",
        "NOAA",
        ALERTS,
        "nws-alerts",
        (1 / 6, 0.05),
        margin_hours=0.5,
    ),
    Model(
        "WMO_Alerts",
        "World alerts",
        "WMO and MeteoAlarm",
        "WMO",
        ALERTS,
        "wmo-alerts",
        (1, 0.2),
    ),
    Model(
        "LibreWXR",
        "Radar",
        "Global composite and nowcast",
        "Multiple",
        ALERTS,
        None,
        **scheduled("librewxr"),
        margin_hours=0.5,
    ),
    # RRFS is only used on request (include=rrfs). Its cycles reach 18 h only every 3 h
    # (US) and 6 h (North America), posted ~2.4 h later and ingested at :50, by the
    # listings of 2026-12-20 to 12-22; the hourly PUBLISH_SCHEDULE_HOURS are estimates.
    Model(
        "RRFS",
        "RRFS",
        "0–18 h",
        "NOAA",
        EXPERIMENTAL,
        "rrfs",
        schedule=(3, 3.0),
        source="rrfs_0-18",
        margin_hours=1.5,
        probe=s3_files(
            "noaa-rrfs-ops-pds",
            RRFS + "3km.f018.conus",
            [RRFS + "3km.f018.conus.grib2", RRFS + "3km.f018.conus.grib2.idx"],
        ),
    ),
    Model(
        "RRFS_6H",
        "RRFS extended",
        "18–83 h",
        "NOAA",
        EXPERIMENTAL,
        "rrfs6h",
        **scheduled("rrfs_18-83"),
        margin_hours=3,
        probe=s3_files(
            "noaa-rrfs-ops-pds",
            RRFS + "3km.f083.conus",
            [RRFS + "3km.f083.conus.grib2", RRFS + "3km.f083.conus.grib2.idx"],
        ),
    ),
    Model(
        "RRFS_SubH",
        "RRFS 15-minute",
        "Next few hours",
        "NOAA",
        EXPERIMENTAL,
        "rrfs-subh",
        **scheduled("rrfssubh"),
        margin_hours=3,
        probe=s3_files(
            "noaa-rrfs-ops-pds",
            RRFS + "3km.subh.f006.conus",
            [
                RRFS + "3km.subh.f006.conus.grib2",
                RRFS + "3km.subh.f006.conus.grib2.idx",
            ],
        ),
    ),
    Model(
        "RRFS_NA",
        "RRFS North America",
        "0–18 h",
        "NOAA",
        EXPERIMENTAL,
        "rrfs-na",
        schedule=(6, 3.0),
        source="rrfs_na_0-18",
        margin_hours=1.5,
        probe=s3_files(
            "noaa-rrfs-ops-pds",
            RRFS + "13km.f018.na",
            [RRFS + "13km.f018.na.grib2", RRFS + "13km.f018.na.grib2.idx"],
        ),
    ),
    Model(
        "RRFS_NA_6H",
        "RRFS North America extended",
        "18–83 h",
        "NOAA",
        EXPERIMENTAL,
        "rrfs-na6h",
        **scheduled("rrfs_na_18-83"),
        margin_hours=3,
        probe=s3_files(
            "noaa-rrfs-ops-pds",
            RRFS + "13km.f083.na",
            [RRFS + "13km.f083.na.grib2", RRFS + "13km.f083.na.grib2.idx"],
        ),
    ),
)


# %% Our side: published runs and ingest Jobs


@dataclass
class Published:
    run: float
    published: float


@dataclass
class JobState:
    """What an ingest's CronJob is doing, from its Jobs (their pods come and go)."""

    suspended: bool = False
    next_start: float | None = None
    last_start: float | None = None  # the last scheduled start
    running_since: float | None = None
    failed_attempts: int = 0  # of the running Job
    finished: float | None = None  # last finished Job
    finished_ok: bool = True
    failure: tuple[str, str] = ("ingest_error", INVESTIGATING)


def parse_time(value: str) -> float:
    """Pointer and Kubernetes times; ones without a zone are UTC."""
    parsed = datetime.fromisoformat(value)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def read_published(remote, key: str) -> Published:
    """The published run of a store. Alert stores have no run time, so it is the
    publish time, which the versioned store's name carries."""
    pointer = json.loads(bytes(obstore.get(remote, f"{key}.current.json").bytes()))
    stamp = pointer["store"].rsplit("/", 1)[1].removesuffix(".zarr")
    published = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    run_time = pointer.get("run_time")
    return Published(
        parse_time(run_time) if run_time else published.timestamp(),
        published.timestamp(),
    )


def cron_times(schedule: str, start: datetime, hours: int) -> list[float]:
    """Start times of an ingest schedule (``minutes hours * * *``, the only form
    the chart uses) from ``start``'s hour on."""
    minutes, on_hours, *rest = schedule.split()
    if rest != ["*", "*", "*"]:
        raise ValueError(f"Unsupported schedule {schedule!r}")
    base = start.replace(minute=0, second=0, microsecond=0)
    return [
        (base + timedelta(hours=back, minutes=int(minute))).timestamp()
        for back in range(hours)
        for minute in minutes.split(",")
        if on_hours == "*"
        or str((base + timedelta(hours=back)).hour) in on_hours.split(",")
    ]


def classify_failure(job: dict, pods: list[dict]) -> tuple[str, str]:
    """(reason, cause) of a failed Job, from its condition and its pods' end."""
    conditions = job.get("status", {}).get("conditions", [])
    ended = [
        state["terminated"]
        for pod in pods
        for status in pod.get("status", {}).get("containerStatuses", [])
        if "terminated" in (state := status.get("state", {}))
    ]
    if any(end.get("reason") == "OOMKilled" for end in ended):
        return "out_of_memory", PIRATE_WEATHER
    if any(c.get("reason") == "DeadlineExceeded" for c in conditions):
        # A slow download or slow processing: the Job can't tell which
        return "timed_out", INVESTIGATING
    if any(DOWNLOAD_FAILURE.search(end.get("message", "")) for end in ended):
        return "download_failed", INVESTIGATING
    return "ingest_error", INVESTIGATING


def job_states(
    cronjobs: list[dict], jobs: list[dict], pods: list[dict], now: float
) -> dict[str, JobState]:
    """The state of every ``ingest-*`` CronJob, by name without the prefix."""
    clock = datetime.fromtimestamp(now, UTC)
    states = {}
    for cronjob in cronjobs:
        name = cronjob["metadata"]["name"]
        if not name.startswith("ingest-"):
            continue
        schedule = cronjob["spec"]["schedule"]
        starts = cron_times(schedule, clock - timedelta(hours=25), 51)
        state = JobState(
            suspended=bool(cronjob["spec"].get("suspend")),
            next_start=min((t for t in starts if t > now), default=None),
            last_start=max((t for t in starts if t <= now), default=None),
        )
        for job in jobs:
            owners = job["metadata"].get("ownerReferences", [])
            if name not in [owner["name"] for owner in owners]:
                continue
            status = job.get("status", {})
            done = {
                c["type"]: parse_time(c["lastTransitionTime"])
                for c in status.get("conditions", [])
                if c["status"] == "True" and c["type"] in ("Complete", "Failed")
            }
            if not done:
                if status.get("startTime"):
                    state.running_since = parse_time(status["startTime"])
                    state.failed_attempts = status.get("failed", 0)
                continue
            finished = max(done.values())
            if state.finished is None or finished > state.finished:
                state.finished = finished
                state.finished_ok = "Complete" in done
                if not state.finished_ok:
                    job_name = job["metadata"]["name"]
                    state.failure = classify_failure(
                        job,
                        [
                            pod
                            for pod in pods
                            if pod["metadata"].get("labels", {}).get("job-name")
                            == job_name
                        ],
                    )
        states[name.removeprefix("ingest-")] = state
    return states


# %% Judging a model


def newest_upstream(model: Model, after: float, now: float) -> Upstream | None:
    """The provider's newest run later than ``after``, or None if it has none.

    A whole run wins over a newer one with files missing, as it does for the
    ingests. Raises OSError or ValueError if the provider can't be read.
    """
    interval = model.schedule[0] * HOUR
    cycles_since = int((now - after) // interval)
    incomplete = None
    for cycle in range(cycles_since, max(cycles_since - MAX_PROBED_CYCLES, 0), -1):
        run = after + cycle * interval
        found = model.probe(datetime.fromtimestamp(run, UTC))
        if found and found.complete:
            return found
        incomplete = incomplete or found
    return incomplete


def judge_model(
    model: Model,
    now: float,
    published: Published | None,
    job: JobState,
    upstream: Upstream | None,
    upstream_known: bool,
) -> dict:
    """The page's row for one model: its status, whose side a problem is on, why.

    ``upstream`` is the provider's newest run after the published one;
    ``upstream_known`` is False when the provider was not or could not be read,
    which is never taken as "nothing new".
    """
    row = {
        "key": model.key,
        "name": model.name,
        "detail": model.detail,
        "provider": model.provider,
        "group": model.group,
        "run": None,
        "published": None,
        "expected": None,
        "next_start": job.next_start,
        "running_since": job.running_since,
        # The run being waited for or processed, so the page can name it
        "new_run": upstream.run if upstream else None,
    }

    def result(status: str, reason: str, cause: str | None = None) -> dict:
        return {
            **row,
            "status": status,
            "cause": cause,
            "code": reason,
            "reason": REASONS[reason],
        }

    if published is None:
        return result("unknown", "no_published_run", INVESTIGATING)
    interval, delay = model.schedule
    expected = published.run + (interval + delay) * HOUR
    row |= {
        "run": published.run,
        "published": published.published,
        "expected": expected,
    }
    if job.suspended:
        return result("paused", "paused")

    running = job.running_since is not None
    new_run = upstream is not None
    if now <= expected + model.margin_hours * HOUR:
        if running and new_run:
            return result("processing", "processing")
        if not running and not job.finished_ok and job.finished > published.published:
            return result("current", "retrying")
        return result("current", "on_schedule")

    # Overdue: why?
    if upstream_known and not new_run:
        return result("late", "provider_late", PROVIDER)
    if new_run and not upstream.complete:
        return result("late", "provider_incomplete", PROVIDER)
    # From here on the provider has posted a run, or could not be checked. A run that is
    # being processed, or waits for its next scheduled start, is late but nobody's fault
    # any more, so it has no cause.
    if running:
        return result("late", "processing_late")
    # Attempts before the run was posted say nothing about it, unless they were for an
    # earlier run that was never published
    skipped = new_run and upstream.run > published.run + interval * HOUR
    since = upstream.posted if new_run and not skipped else published.published
    if job.finished is not None and not job.finished_ok and job.finished >= since:
        reason, cause = job.failure
        return result("failed", reason, cause)
    if new_run:
        if job.last_start is not None and job.last_start < upstream.posted:
            return result("late", "waiting")
        return result("late", "not_picked_up", INVESTIGATING)
    return result("late", "overdue", INVESTIGATING)


# %% Judging the API


def remember_published(
    remembered: dict, published: dict[str, Published], now: float
) -> dict[str, list]:
    """Each source's recent publications as ``[published, run]``, oldest first.

    A stack copies new runs every few minutes, so it owes the newest run published
    over ``STACK_SYNC_SECONDS`` ago (``owed_runs``). The pointer alone can't tell which
    that is: sources publishing every 10-15 minutes always have a newer one, and a
    model may skip cycles. So the publications since then are kept, plus the owed one.
    """
    result = dict(remembered)  # keeps a source whose pointer couldn't be read this time
    for source, newest in published.items():
        seen = list(remembered.get(source, []))
        if not seen or seen[-1][0] < newest.published:
            seen.append([newest.published, newest.run])
        old = [item for item in seen if now - item[0] >= STACK_SYNC_SECONDS]
        result[source] = old[-1:] + seen[len(old) :]
    return result


def owed_runs(remembered: dict[str, list], now: float) -> dict[str, float]:
    """The run every stack must be serving by now, for each source that has one."""
    return {
        source: run
        for source, seen in remembered.items()
        for published, run in seen  # oldest first, so the newest one owed wins
        if now - published >= STACK_SYNC_SECONDS
    }


def judge_api(
    name: str, detail: str, source_times: dict | None, owed: dict[str, float]
) -> dict:
    """One API stack, from the ``flags.sourceTimes`` it answered with, against
    the ``owed_runs``."""
    status, reason, cause = "unknown", "api_unchecked", INVESTIGATING
    if source_times is None:
        status, reason, cause = "failed", "api_down", PIRATE_WEATHER
    else:
        try:
            behind = [
                parse_source_time(served) < owed[source] - 60
                for source, served in source_times.items()
                if source in owed
            ]
        except (AttributeError, TypeError, ValueError):
            # One stack's odd answer must not stop the whole page from updating
            logger.exception("Could not read the source times of %s", name)
            behind = []
        if any(behind):
            status, reason, cause = "late", "api_stale", PIRATE_WEATHER
        elif behind:
            status, reason, cause = "current", "api_ok", None
    return {
        "key": f"api_{name}".lower().replace(" ", "_"),
        "name": name,
        "detail": detail,
        "status": status,
        "cause": cause,
        "reason": REASONS[reason],
    }


def parse_source_time(value: str) -> float:
    """A flags.sourceTimes value: ``2026-12-22 02Z`` or ``2026-12-22 03:20Z``."""
    has_minutes = ":" in value
    return (
        datetime.strptime(value, "%Y-%m-%d %H:%MZ" if has_minutes else "%Y-%m-%d %HZ")
        .replace(tzinfo=UTC)
        .timestamp()
    )


def fetch_source_times(address: str, host: str, api_key: str) -> dict | None:
    """``flags.sourceTimes`` from one stack, or None if it fails twice.

    Every stack answers to the same hostname, so it is reached at its own load
    balancer's address with the public name for TLS and routing.
    """
    import socket

    path = (
        f"/forecast/{api_key}/40.71,-74.01"
        # sourceTimes lists only what the returned blocks used, so ask for them all
        "?version=2&exclude=alerts&include=rrfs"
    )
    tls = ssl.create_default_context()
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    for attempt in range(2):
        connection = http.client.HTTPSConnection(host, timeout=HTTP_TIMEOUT_SECONDS)
        try:
            raw = socket.create_connection((address, 443), HTTP_TIMEOUT_SECONDS)
            connection.sock = tls.wrap_socket(raw, server_hostname=host)
            connection.request("GET", path, headers={"User-Agent": USER_AGENT})
            response = connection.getresponse()
            if response.status == 200:
                try:
                    source_times = json.loads(response.read())["flags"]["sourceTimes"]
                except (KeyError, TypeError, ValueError):
                    source_times = None
                # It answered, so it is up: {} makes its data "unchecked", not down
                return source_times if isinstance(source_times, dict) else {}
            # Never log the path: it holds the API key
            logger.warning("API at %s answered %s", address, response.status)
        except (OSError, http.client.HTTPException) as err:
            logger.warning("API at %s failed: %s", address, type(err).__name__)
        finally:
            connection.close()
        if attempt == 0:
            time.sleep(5)
    return None


# %% History

# Sources publishing more often than this skip cycles routinely, and it doesn't matter
SKIPPED_MIN_INTERVAL_HOURS = 6


def find_skipped(previous: dict, rows: list[dict], now: float) -> dict[str, list]:
    """Runs that were never published because a newer one replaced them, by key, as
    ``[time noticed, run]``. ``previous`` is the last ``status.json``."""
    before = {row["key"]: row.get("run") for row in previous.get("models", [])}
    intervals = {model.key: model.schedule[0] for model in MODELS}
    skipped = {}
    for row in rows:
        interval = intervals.get(row["key"], 0)
        last_run, run = before.get(row["key"]), row.get("run")
        if interval < SKIPPED_MIN_INTERVAL_HOURS or not last_run or not run:
            continue
        cycles = round((run - last_run) / (interval * HOUR))
        if cycles > 1:
            skipped[row["key"]] = [
                [now, last_run + cycle * interval * HOUR] for cycle in range(1, cycles)
            ]
    return skipped


def update_history(history: dict, rows: list[dict], now: float) -> dict:
    """Append each row's state if it changed, and drop what is over 7 days old.

    ``items`` maps a key to ``[time, state]`` changes, oldest first. The change
    in force at the start of the window is kept, so the window has no hole.
    """
    items = {key: list(changes) for key, changes in history.get("items", {}).items()}
    last_seen = history.get("updated")
    missed = last_seen is not None and now - last_seen > COLLECTION_GAP_SECONDS
    for row in rows:
        state = "current" if row["status"] == "processing" else row["status"]
        if row.get("cause") and state != "current":
            state = f"{state}:{row['cause']}"
        changes = items.setdefault(row["key"], [])
        if missed and changes:
            changes.append([last_seen, "no_data"])
        if not changes or changes[-1][1] != state:
            changes.append([now, state])
    window_start = now - HISTORY_SECONDS
    shown = {row["key"] for row in rows}
    for key in list(items):
        if key not in shown:
            del items[key]
            continue
        old = [change for change in items[key] if change[0] <= window_start]
        items[key] = old[-1:] + [c for c in items[key] if c[0] > window_start]
    return {"since": history.get("since", now), "updated": now, "items": items}


# %% Collection


def kubernetes_lists() -> tuple[list[dict], list[dict], list[dict]]:
    """CronJobs, Jobs and ingest pods in this namespace. In a pod it uses the
    service account; elsewhere, ``STATUS_K8S_API`` (a ``kubectl proxy``)."""
    account = "/var/run/secrets/kubernetes.io/serviceaccount"
    api = os.getenv("STATUS_K8S_API")
    options, headers = {}, {}
    if api is None:
        api = "https://kubernetes.default.svc"
        options["context"] = ssl.create_default_context(cafile=f"{account}/ca.crt")
        with open(f"{account}/token") as fh:
            headers["Authorization"] = f"Bearer {fh.read().strip()}"
    namespace = os.getenv("STATUS_NAMESPACE", "pirate-weather")

    def items(path: str) -> list[dict]:
        _, body = http_get(api + path, headers=headers, **options)
        return json.loads(body)["items"]

    batch = f"/apis/batch/v1/namespaces/{namespace}"
    return (
        items(f"{batch}/cronjobs"),
        items(f"{batch}/jobs"),
        items(f"/api/v1/namespaces/{namespace}/pods?labelSelector=app%3Dingest"),
    )


def collect_model(
    model: Model, remote, jobs: dict[str, JobState] | None, now: float
) -> tuple[dict, Published | None]:
    """Gather what ``judge_model`` needs for one model, and judge it."""
    try:
        published = read_published(remote, model.key)
    except (OSError, ValueError, KeyError, obstore.exceptions.BaseError):
        logger.exception("Could not read the published run of %s", model.key)
        published = None
    upstream, known = None, False
    if model.probe and published:
        try:
            upstream = newest_upstream(model, published.run, now)
            known = True
        except (OSError, ValueError, ElementTree.ParseError) as err:
            logger.warning("Could not check the provider of %s: %r", model.key, err)
    job = (jobs or {}).get(model.job, JobState())
    return judge_model(model, now, published, job, upstream, known), published


def read_feed(feed, name: str) -> dict:
    """An earlier output file, or an empty one on the first run."""
    try:
        return json.loads(bytes(obstore.get(feed, name).bytes()))
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        return {}


def write_feed(feed, name: str, payload: dict) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    if isinstance(feed, obstore.store.LocalStore):
        obstore.put(feed, name, body)
        return
    obstore.put(
        feed,
        name,
        body,
        attributes={
            "Content-Type": "application/json",
            "Cache-Control": "public, max-age=60",
        },
    )


def collect(remote, feed, now: float) -> dict:
    """One collection: judge everything, then write the two public files."""
    try:
        jobs = job_states(*kubernetes_lists(), now)
    except (OSError, ValueError, KeyError):
        # The data alone still says what is late, just not why
        logger.exception("Could not read the ingest Jobs")
        jobs = None

    with ThreadPoolExecutor(max_workers=8) as pool:
        collected = list(
            pool.map(lambda model: collect_model(model, remote, jobs, now), MODELS)
        )
    rows = [row for row, _ in collected]
    earlier = read_feed(feed, "history.json")
    remembered = remember_published(
        earlier.get("published", {}),
        {
            model.source: published
            for model, (_, published) in zip(MODELS, collected, strict=True)
            if model.source and published
        },
        now,
    )
    owed = owed_runs(remembered, now)

    # STATUS_API_STACKS: "Europe=192.0.2.1,North America=192.0.2.2"
    api_rows = []
    api_key = os.getenv("STATUS_API_KEY")
    host = os.getenv("STATUS_API_HOST", "api.pirateweather.net")
    for stack in filter(None, os.getenv("STATUS_API_STACKS", "").split(",")):
        name, _, address = stack.partition("=")
        source_times = fetch_source_times(address, host, api_key)
        api_rows.append(judge_api(name, "Forecast API", source_times, owed))

    status = {"generated": now, "api": api_rows, "models": rows}
    history = update_history(earlier, api_rows + rows, now)
    history["published"] = remembered
    skipped = earlier.get("skipped", {})
    for key, runs in find_skipped(read_feed(feed, "status.json"), rows, now).items():
        # Already recorded if the last collection could not write its status.json
        known = {run for _, run in skipped.setdefault(key, [])}
        skipped[key].extend(item for item in runs if item[1] not in known)
    history["skipped"] = {
        key: recent
        for key, runs in skipped.items()
        if (recent := [item for item in runs if item[0] > now - HISTORY_SECONDS])
    }
    write_feed(feed, "history.json", history)
    write_feed(feed, "status.json", status)
    return status


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    save_type = os.getenv("save_type", "S3")
    remote = open_remote(os.environ["REMOTE_PATH"], save_type)
    feed = open_feed()
    now = calendar.timegm(time.gmtime())
    status = collect(remote, feed, now)
    counts: dict[str, int] = {}
    for row in status["models"] + status["api"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        if row["status"] not in ("current", "processing"):
            logger.info("%s: %s (%s)", row["key"], row["status"], row["reason"])
    logger.info("Status written: %s", counts)


def open_feed():
    """Where the public files go: ``STATUS_FEED_PATH``, a directory or, with
    ``STATUS_FEED_KEY`` set, a bucket. Its key is separate from the forecast
    bucket's so that neither can write the other."""
    path = os.environ["STATUS_FEED_PATH"]
    key = os.getenv("STATUS_FEED_KEY")
    if key is None:
        return obstore.store.LocalStore(path)
    bucket, _, prefix = path.strip("/").partition("/")
    return obstore.store.S3Store(
        bucket,
        prefix=prefix or None,
        endpoint=os.environ["STATUS_FEED_ENDPOINT"],
        region=os.environ["STATUS_FEED_REGION"],
        access_key_id=key,
        secret_access_key=os.environ["STATUS_FEED_SECRET"],
        # OVH has no public-read bucket policy, so each file is made public as it is written
        client_options={"default_headers": {"x-amz-acl": "public-read"}},
    )


if __name__ == "__main__":
    main()
