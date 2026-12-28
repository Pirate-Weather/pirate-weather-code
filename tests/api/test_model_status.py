"""The public status page's collector (API.model_status): what it says about a
model, and above all whose side it puts a problem on."""

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import obstore.store
import pytest

from API import model_status
from API.model_status import JobState, Published, Upstream, judge_model

HOUR = 3600


def at(text: str) -> float:
    return datetime.fromisoformat(f"2026-12-{text}:00+00:00").timestamp()


GFS = next(model for model in model_status.MODELS if model.key == "GFS")
# GFS publishes 5.5 h after its cycle: the 18Z run is expected at 23:30 and
# called late from 00:30.
GFS_12Z = Published(run=at("21 12:00"), published=at("21 17:25"))
ON_TIME, OVERDUE = at("21 23:10"), at("22 01:00")
POSTED = Upstream(at("21 18:00"), complete=True, posted=at("21 22:34"))
HOLED = Upstream(at("21 18:00"), complete=False, posted=at("21 22:34"))
RUNNING = JobState(running_since=at("21 23:00"), last_start=at("21 23:00"))
FAILED = JobState(finished=at("21 23:20"), finished_ok=False, last_start=at("21 23:00"))
OOM = JobState(
    finished=at("21 23:20"),
    finished_ok=False,
    failure=("out_of_memory", "pirate_weather"),
)
# Its last attempt ended before the provider posted the run
FAILED_EARLY = JobState(
    finished=at("21 17:20"), finished_ok=False, last_start=at("21 17:00")
)


@pytest.mark.parametrize(
    ("case", "now", "job", "upstream", "known", "status", "cause"),
    [
        ("nothing new yet", ON_TIME, JobState(), None, True, "current", None),
        ("posted, job not due", ON_TIME, JobState(), POSTED, True, "current", None),
        ("being processed", ON_TIME, RUNNING, POSTED, True, "processing", None),
        ("only checking", ON_TIME, RUNNING, None, True, "current", None),
        ("a retry can still make it", ON_TIME, FAILED, POSTED, True, "current", None),
        ("provider unreadable", ON_TIME, JobState(), None, False, "current", None),
        ("provider late", OVERDUE, JobState(), None, True, "late", "provider"),
        # Jobs also fail while a provider is late; that isn't the reason it is
        ("late and failing", OVERDUE, FAILED, None, True, "late", "provider"),
        ("files missing", OVERDUE, FAILED, HOLED, True, "late", "provider"),
        ("still running", OVERDUE, RUNNING, POSTED, True, "late", None),
        ("failed", OVERDUE, FAILED, POSTED, True, "failed", "investigating"),
        ("out of memory", OVERDUE, OOM, POSTED, True, "failed", "pirate_weather"),
        # Up at last, and waiting for the next scheduled start: no longer the provider
        ("posted late", OVERDUE, FAILED_EARLY, POSTED, True, "late", None),
        # An unreadable provider is never blamed
        ("unknown why", OVERDUE, JobState(), None, False, "late", "investigating"),
    ],
)
def test_who_a_problem_is_put_on(case, now, job, upstream, known, status, cause):
    row = judge_model(GFS, now, GFS_12Z, job, upstream, known)
    assert (row["status"], row["cause"]) == (status, cause), case


def test_a_missed_run_is_not_current_when_a_newer_one_appears():
    """ECMWF 2026-12-21: 00Z failed for good, 12Z appeared at 21:56. The page has
    to stay late until something is published, not turn green because the newest
    run hasn't been tried."""
    published = Published(at("20 12:00"), at("20 23:40"))
    ecmwf = next(model for model in model_status.MODELS if model.key == "ECMWF")
    failed = JobState(finished=at("21 13:29"), finished_ok=False)
    newer = Upstream(at("21 12:00"), complete=True, posted=at("21 21:56"))
    row = judge_model(ecmwf, at("21 22:00"), published, failed, newer, True)
    assert (row["status"], row["cause"]) == ("failed", "investigating")
    # Without a failed Job on record it is still our run that was missed
    row = judge_model(ecmwf, at("21 22:00"), published, JobState(), newer, True)
    assert (row["status"], row["cause"]) == ("late", "investigating")


def test_a_run_posted_after_its_job_is_named_then_recorded_as_skipped():
    """HRDPS 2026-12-23: 06Z was posted at 10:56, after its 10:00 job, so the 16:00 job
    took 12Z and 06Z was never published. The page called the wait "investigating" and
    never said 06Z was skipped (pirateweather#724)."""
    hrdps = next(model for model in model_status.MODELS if model.key == "HRDPS")
    published = Published(at("23 00:00"), at("23 04:11"))
    job = JobState(last_start=at("23 10:00"), next_start=at("23 16:00"))

    def judge(now, run, posted, job=job):
        upstream = Upstream(at(run), complete=True, posted=at(posted))
        return judge_model(hrdps, at(now), published, job, upstream, True)

    waiting = judge("23 11:20", "23 06:00", "23 10:56")
    assert (waiting["code"], waiting["cause"]) == ("waiting", None)
    assert waiting["new_run"] == at("23 06:00")
    # A newer run appearing doesn't turn the same wait into a problem on our side
    assert judge("23 15:40", "23 12:00", "23 15:31")["code"] == "waiting"
    running = JobState(running_since=at("23 16:00"), last_start=at("23 16:00"))
    row = judge("23 16:05", "23 12:00", "23 15:31", running)
    assert (row["code"], row["new_run"]) == ("processing_late", at("23 12:00"))

    before = {"models": [{"key": "HRDPS", "run": at("23 00:00")}]}
    after = [{"key": "HRDPS", "run": at("23 12:00")}]
    now = at("23 16:15")
    assert model_status.find_skipped(before, after, now) == {
        "HRDPS": [[now, at("23 06:00")]]
    }
    assert model_status.find_skipped({"models": after}, after, now) == {}


def _listing(keys: list[str]) -> bytes:
    contents = "".join(
        f"<Contents><Key>{key}</Key><Size>5</Size>"
        "<LastModified>2026-12-21T22:34:00.000Z</LastModified></Contents>"
        for key in keys
    )
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{contents}</ListBucketResult>"
    ).encode()


def test_bucket_listing_finds_holes_and_never_guesses(monkeypatch):
    names = [f"gfs.%Y%m%d/%H/f{lead:03d}" for lead in (1, 2, 3)]
    probe = model_status.s3_files("bucket", "gfs.%Y%m%d/%H/f", names)
    run = datetime(2026, 12, 21, 18, tzinfo=UTC)
    keys = [run.strftime(name) for name in names]

    def answer(body):
        monkeypatch.setattr(model_status, "http_get", lambda url: ({}, body))

    answer(_listing(keys))
    assert probe(run).complete
    answer(_listing([keys[0], keys[2]]))
    assert not probe(run).complete
    answer(_listing(keys[:2]))
    assert probe(run) is None
    # An error page is not an empty listing: it must not read as "not posted"
    answer(b"<html><body>Service unavailable</body></html>")
    with pytest.raises(ValueError):
        probe(run)


def _cronjob(name: str, schedule: str) -> dict:
    return {
        "metadata": {"name": f"ingest-{name}"},
        "spec": {"schedule": schedule, "suspend": False},
    }


def test_collection_end_to_end_keeps_internals_private(tmp_path, monkeypatch):
    """From published pointers, Jobs and provider answers to the public files:
    a failed GFS ingest is explained, and nothing of its traceback gets out."""
    now = OVERDUE
    store, feed = tmp_path / "store", tmp_path / "feed"
    store.mkdir()
    feed.mkdir()
    (store / "GFS.current.json").write_text(
        json.dumps(
            {"store": "GFS/20261221T172500Z.zarr", "run_time": "2026-12-21 12:00:00"}
        )
    )
    secret = "s3://private-bucket/GFS wgrib2 /scratch/GFS ConnectionError"
    failed_job = {
        "metadata": {
            "name": "ingest-gfs-1",
            "ownerReferences": [{"name": "ingest-gfs"}],
        },
        "status": {
            "conditions": [
                {
                    "type": "Failed",
                    "status": "True",
                    "reason": "BackoffLimitExceeded",
                    "lastTransitionTime": "2026-12-21T23:20:00Z",
                }
            ]
        },
    }
    pod = {
        "metadata": {"labels": {"job-name": "ingest-gfs-1"}},
        "status": {
            "containerStatuses": [
                {"state": {"terminated": {"reason": "Error", "message": secret}}}
            ]
        },
    }
    monkeypatch.setattr(
        model_status,
        "kubernetes_lists",
        lambda: ([_cronjob("gfs", "0 5,11,17,23 * * *")], [failed_job], [pod]),
    )

    def http_get(url, **kwargs):
        if "noaa-gfs" not in url:
            raise urllib.error.URLError("offline")
        run = datetime(2026, 12, 21, 18, tzinfo=UTC)
        prefix = run.strftime("gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.0p25.f")
        if prefix not in url:
            return {}, _listing([])
        leads = [*range(1, 121), *range(123, 241, 3)]
        return {}, _listing(
            [f"{prefix}{lead:03d}{end}" for lead in leads for end in ("", ".idx")]
        )

    monkeypatch.setattr(model_status, "http_get", http_get)
    monkeypatch.delenv("STATUS_API_STACKS", raising=False)
    remote = obstore.store.LocalStore(str(store))
    feed_store = obstore.store.LocalStore(str(feed))
    model_status.collect(remote, feed_store, now)

    status = json.loads((feed / "status.json").read_text())
    rows = {row["key"]: row for row in status["models"]}
    assert rows["GFS"]["status"] == "failed"
    assert rows["GFS"]["reason"] == model_status.REASONS["download_failed"]
    assert rows["GFS"]["cause"] == "investigating"
    assert rows["GFS"]["next_start"] == at("22 05:00")
    # A model whose pointer can't be read is unknown, never green
    assert rows["HRRR"]["status"] == "unknown"
    public = "".join(path.read_text() for path in feed.iterdir())
    for private in ("private-bucket", "scratch", "ingest-gfs", "ConnectionError"):
        assert private not in public


def test_reply_cut_short_only_costs_its_own_check(tmp_path, monkeypatch):
    """A provider, or the Kubernetes API, that drops the connection part-way through a
    reply ended the whole collection (IncompleteRead is not an OSError), so the page
    went stale for every model. The other models must still be checked and written.
    """
    listing = _listing([])

    class CutReply(BaseHTTPRequestHandler):
        def do_GET(self):
            cut = "noaa-gfs" in self.path or "/apis/batch" in self.path
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"%x\r\n" % len(listing))
            self.wfile.write(listing[:50] if cut else listing + b"\r\n0\r\n\r\n")
            self.close_connection = True

        do_HEAD = do_GET
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), CutReply)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    local = f"http://127.0.0.1:{server.server_port}/"
    urlopen = urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda request, **kwargs: urlopen(local + request.full_url, timeout=5),
    )
    monkeypatch.setenv("STATUS_K8S_API", "http://kubernetes")
    monkeypatch.delenv("STATUS_API_STACKS", raising=False)
    for key in ("GFS", "HRRR"):
        (tmp_path / f"{key}.current.json").write_text(
            json.dumps(
                {
                    "store": f"{key}/20261221T172500Z.zarr",
                    "run_time": "2026-12-21 12:00:00",
                }
            )
        )
    store = obstore.store.LocalStore(str(tmp_path))
    try:
        model_status.collect(store, store, OVERDUE)
    finally:
        server.shutdown()
        server.server_close()

    status = json.loads((tmp_path / "status.json").read_text())
    codes = {row["key"]: row["code"] for row in status["models"]}
    assert codes["GFS"] == "overdue"  # late, and the provider could not be checked
    assert codes["HRRR"] == "provider_late"  # checked: nothing newer is posted


def test_failed_status_write_records_a_skipped_run_once(tmp_path, monkeypatch):
    """history.json is written before status.json. When the second write failed, the
    next collection compared against the old status again and the page listed the same
    skipped run twice. It must stay listed once, with the time it was first noticed.
    """

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(model_status, "http_get", offline)
    monkeypatch.setattr(model_status, "kubernetes_lists", offline)
    monkeypatch.delenv("STATUS_API_STACKS", raising=False)
    store = obstore.store.LocalStore(str(tmp_path))

    def publish(run):
        (tmp_path / "GFS.current.json").write_text(
            json.dumps({"store": "GFS/20261221T172500Z.zarr", "run_time": run})
        )

    publish("2026-12-21 00:00:00")
    model_status.collect(store, store, OVERDUE)
    publish("2026-12-21 12:00:00")
    write_feed = model_status.write_feed

    def status_write_fails(feed, name, payload):
        if name == "status.json":
            raise OSError("object storage did not answer")
        write_feed(feed, name, payload)

    monkeypatch.setattr(model_status, "write_feed", status_write_fails)
    with pytest.raises(OSError):
        model_status.collect(store, store, OVERDUE + 300)
    monkeypatch.setattr(model_status, "write_feed", write_feed)
    model_status.collect(store, store, OVERDUE + 600)

    history = json.loads((tmp_path / "history.json").read_text())
    assert history["skipped"] == {"GFS": [[OVERDUE + 300, at("21 06:00")]]}


def test_our_own_error_text_never_blames_the_provider():
    """ "is not posted" in our log is what our ingest saw, not a check of the provider."""
    for message in ("HRRR f18 is not posted with its index", "ConnectionError", "?"):
        pod = {
            "status": {
                "containerStatuses": [{"state": {"terminated": {"message": message}}}]
            }
        }
        assert model_status.classify_failure({}, [pod])[1] == "investigating"


def test_source_names_match_the_api():
    """A name the API never sends would silently skip that model's served-run check."""
    from API.forecast_sources import _SOURCE_TIME_KEYS

    assert model_status.SOURCE_TIME_NAMES == {
        source: key for key, source in _SOURCE_TIME_KEYS.items()
    }


def test_history_keeps_changes_and_marks_missing_collections():
    def row(status, cause=None):
        return [{"key": "GFS", "status": status, "cause": cause}]

    start = at("10 00:00")
    history = model_status.update_history({}, row("current"), start)
    history = model_status.update_history(history, row("processing"), start + 300)
    assert history["items"]["GFS"] == [[start, "current"]]  # processing is healthy
    # The collector was down for two hours: unknown, not "still current"
    back = start + 300 + 2 * HOUR
    history = model_status.update_history(history, row("late", "provider"), back)
    assert history["items"]["GFS"][1:] == [
        [start + 300, "no_data"],
        [back, "late:provider"],
    ]
    # Eight days later only the state in force at the window's start is left
    history["updated"] = back + 8 * 24 * HOUR - 300
    history = model_status.update_history(
        history, row("late", "provider"), back + 8 * 24 * HOUR
    )
    assert history["items"]["GFS"] == [[back, "late:provider"]]


def test_api_stack_serving_old_runs_is_not_healthy():
    """Published is not served: a stack whose store sync is stuck still answers.
    What it owes is the newest run published over 30 minutes ago."""

    def publish(seen, source, run, published):
        """The collection that first sees this publication."""
        runs = {source: Published(at(run), at(published))}
        return model_status.remember_published(seen, runs, at(published))

    def judge(seen, now, served):
        owed = model_status.owed_runs(seen, at(now))
        return model_status.judge_api("Europe", "", served, owed)["status"]

    # A 6-hourly model: a new publication neither excuses a stack that never got the
    # run before it, nor counts against one that has until the copy time is up
    seen = publish({}, "rrfs_na_0-18", "22 00:00", "22 02:52")
    seen = publish(seen, "rrfs_na_0-18", "22 06:00", "22 07:51")
    assert judge(seen, "22 07:55", {"rrfs_na_0-18": "2026-12-21 18Z"}) == "late"
    assert judge(seen, "22 07:55", {"rrfs_na_0-18": "2026-12-22 00Z"}) == "current"
    assert judge(seen, "22 08:25", {"rrfs_na_0-18": "2026-12-22 00Z"}) == "late"

    # One publishing every 15 minutes always has a run too new to expect
    seen = {}
    for run, published in (
        ("22 01:45", "22 02:10"),
        ("22 02:00", "22 02:25"),
        ("22 02:15", "22 02:40"),
        ("22 02:30", "22 02:55"),
    ):
        seen = publish(seen, "rtma_ru", run, published)
    assert judge(seen, "22 03:00", {"rtma_ru": "2026-12-22 02:00Z"}) == "current"
    assert judge(seen, "22 03:00", {"rtma_ru": "2026-12-22 01:45Z"}) == "late"
    assert len(seen["rtma_ru"]) <= 3  # does not grow
    # A pointer that can't be read for one collection doesn't wipe the record
    assert model_status.remember_published(seen, {}, at("22 02:58")) == seen

    # Not answering is down. Nothing to compare, or an unreadable answer, is unknown,
    # and must not raise: that would stop every other feed from updating
    assert judge(seen, "22 03:00", None) == "failed"
    assert judge(seen, "22 03:00", {}) == "unknown"
    assert judge(seen, "22 03:00", {"rtma_ru": "yesterday"}) == "unknown"


def test_rrfs_is_not_late_between_its_real_cycles():
    """2026-12-22: the North America 00Z run was published at 02:52 and NOAA posted no
    other until 06Z at 07:51, as on every day. That is not a late provider."""
    model = next(model for model in model_status.MODELS if model.key == "RRFS_NA")
    published = Published(at("22 00:00"), at("22 02:52"))
    row = judge_model(model, at("22 08:00"), published, JobState(), None, True)
    assert row["status"] == "current"
