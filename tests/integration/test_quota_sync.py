"""Quota counters synced across stacks through the Postgres hub (API.quota_sync),
against a real Valkey and Postgres. Opt-in, outside the default offline suite:

    QUOTA_TEST_VALKEY_URL=redis://127.0.0.1:6379 \
    QUOTA_TEST_PG_DSN=postgresql://user:pass@127.0.0.1/db python -m pytest tests/integration

CI runs them in the "quota-integration" job, with both as service containers.
The tests create (and drop) the table quota_counter and use Valkey DBs 11-13.
"""

import contextlib
import ctypes
import datetime as dt
import os
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from API.quota_sync import Hub, QuotaSync, Store, _env_hub, applied_hash

VALKEY_URL = os.getenv("QUOTA_TEST_VALKEY_URL")
PG_DSN = os.getenv("QUOTA_TEST_PG_DSN")
needs_servers = pytest.mark.skipif(
    not (VALKEY_URL and PG_DSN),
    reason="QUOTA_TEST_VALKEY_URL / QUOTA_TEST_PG_DSN not set",
)

# The current month: the sync expires a month's counters soon after it ends.
THIS_MONTH = dt.datetime.now(dt.UTC).replace(
    day=1, hour=0, minute=0, second=0, microsecond=0
)
MONTH = (
    "ratelimit:00000000-0000-0000-0000-000000000000:00000000-0000-0000-0000-000000000000:{c}:"
    f"{int(THIS_MONTH.timestamp()) * 1000}:month"
)
KEY = MONTH.format(c="944597ef-1111-2222-3333-444455556666")
KEY2 = MONTH.format(c="426a1311-1111-2222-3333-444455556666")


@pytest.fixture
def servers():
    import psycopg
    import valkey

    clients = []
    for db in (11, 12, 13):
        client = valkey.Valkey.from_url(VALKEY_URL, db=db)
        client.flushdb()
        clients.append(client)
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS quota_counter")
        conn.execute(
            """CREATE TABLE quota_counter (
                 key text NOT NULL, member text NOT NULL, own_total bigint NOT NULL,
                 expires_at timestamptz NOT NULL, updated_at timestamptz NOT NULL,
                 PRIMARY KEY (key, member))"""
        )

    def hub():
        return Hub(lambda: psycopg.connect(PG_DSN, autocommit=True))

    yield clients, hub
    for client in clients:
        client.flushdb()


def kong(client, key, n=1):
    """What Kong's redis policy does per request (MONITOR, 2026-12-21): INCR, and
    EXPIRE 30 days when that created the key."""
    for _ in range(n):
        if client.incr(key) == 1:
            client.expire(key, 2_592_000)


def value(client, key):
    raw = client.get(key)
    return int(raw) if raw is not None else None


def full(*syncs):
    for sync in syncs:
        sync.cycle(full=True)


@needs_servers
def test_two_stacks_converge_and_repeated_cycles_dont_double_count(servers):
    """Both regions must enforce the combined count, and syncing again must not add it twice."""
    (a, b, _), hub = servers
    sa = QuotaSync(hub(), [Store(a, "rbx/pod-a")])
    sb = QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    kong(a, KEY, 5)
    kong(b, KEY, 3)
    kong(b, KEY2, 2)
    full(sa, sb, sa)
    assert (value(a, KEY), value(b, KEY)) == (8, 8)
    assert (value(a, KEY2), value(b, KEY2)) == (2, 2)
    for _ in range(3):
        full(sa, sb)
    assert (value(a, KEY), value(b, KEY)) == (8, 8)
    kong(a, KEY, 2)
    full(sa, sb, sa)
    assert (value(a, KEY), value(b, KEY)) == (10, 10)


@needs_servers
def test_kong_increments_during_a_sync_are_kept(servers):
    """Requests that Kong counts while a sync runs must not be lost."""
    (a, b, _), hub = servers
    store_a = Store(a, "rbx/pod-a")
    sa, sb = QuotaSync(hub(), [store_a]), QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    kong(a, KEY, 4)
    kong(b, KEY, 4)
    real_apply = store_a.apply

    def apply_with_traffic(rows):
        kong(a, KEY, 1)  # a request lands between the read and the apply
        return real_apply(rows)

    store_a.apply = apply_with_traffic
    full(sb, sa)
    store_a.apply = real_apply
    full(sa, sb, sa)
    assert (value(a, KEY), value(b, KEY)) == (9, 9)


@needs_servers
def test_a_crash_between_push_and_apply_does_not_double_count(servers):
    """A sync killed halfway must not charge customers twice after the restart."""
    (a, b, _), hub = servers
    store_a = Store(a, "rbx/pod-a")
    sa, sb = QuotaSync(hub(), [store_a]), QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    kong(a, KEY, 5)
    kong(b, KEY, 3)
    full(sb)

    def crash(rows):
        raise ConnectionError("sync killed mid-cycle")

    real_apply, store_a.apply = store_a.apply, crash
    full(sa)  # pushed, then failed to apply
    store_a.apply = real_apply
    full(sa, sb, sa, sa)
    assert (value(a, KEY), value(b, KEY)) == (8, 8)


@needs_servers
def test_a_wiped_store_rejoins_as_a_new_member_with_the_global_count(servers):
    """A replaced pod starts empty: customers must not get a fresh allowance."""
    (a, b, _), hub = servers
    store_a = Store(a, "rbx/pod-a")
    sa, sb = QuotaSync(hub(), [store_a]), QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    kong(a, KEY, 5)
    kong(b, KEY, 3)
    full(sa, sb, sa)
    a.flushdb()  # Valkey restarted empty: a new run_id
    real_info = a.info
    a.info = lambda section=None: {**real_info(section), "run_id": "f" * 40}
    full(sa)
    assert value(a, KEY) == 8  # reseeded, not reset to 0
    kong(a, KEY, 1)
    full(sa, sb, sa)
    assert (value(a, KEY), value(b, KEY)) == (9, 9)


@needs_servers
def test_counters_the_sync_creates_or_finds_without_ttl_get_one(servers):
    """A counter without an expiry would stay in the store for ever."""
    (a, b, _), hub = servers
    sa, sb = (
        QuotaSync(hub(), [Store(a, "rbx/pod-a")]),
        QuotaSync(hub(), [Store(b, "bhs/pod-b")]),
    )
    kong(b, KEY, 3)
    full(sb, sa)
    assert value(a, KEY) == 3 and a.ttl(KEY) > 0
    a.persist(KEY)
    kong(b, KEY, 1)
    full(sb, sa)
    assert value(a, KEY) == 4 and a.ttl(KEY) > 0


@needs_servers
def test_a_month_counter_outlives_a_31_day_month(servers):
    """Kong gives a month counter 30 days, so one created on 1 January restarted on
    the 31st and customers got a fresh allowance. The counter, the record of what
    was added to it, and the counts a replaced pod left in the hub (still with 30
    days) must all last until February; a day counter keeps Kong's expiry."""
    (a, b, _), hub = servers
    # Next January, so that no expiry here has passed whenever this test runs.
    january = dt.datetime(dt.datetime.now(dt.UTC).year + 1, 1, 1, tzinfo=dt.UTC)
    february = january.replace(month=2).timestamp()
    start = int(january.timestamp())
    month = f"ratelimit:a:b:customer:{start * 1000}:month"
    day = f"ratelimit:a:b:customer:{start * 1000}:day"
    sa = QuotaSync(hub(), [Store(a, "rbx/pod-a")])
    sb = QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    for client, n in ((a, 5), (b, 3)):
        kong(client, month, n)
        client.expireat(month, start + 30 * 86_400)
        kong(client, day, n)
        client.expireat(day, start + 86_400)
    # On day 31 the replaced pod's row has expired, by its own 30 days.
    hub()._db().execute(
        "INSERT INTO quota_counter VALUES (%s, 'rbx/old', 100, now() - interval '1 hour', now())",
        (month,),
    )
    full(sa, sb, sa, sb)
    for client in (a, b):
        assert (value(client, month), value(client, day)) == (108, 8)
        assert client.expiretime(month) > february
        assert client.expiretime(applied_hash(month)) > client.expiretime(month)
        assert client.expiretime(day) == start + 86_400


@needs_servers
def test_a_dry_run_store_is_never_written(servers):
    """A dry run must not change what customers are charged."""
    (a, b, c), hub = servers
    sa = QuotaSync(
        hub(), [Store(a, "rbx/pod-a"), Store(c, "aws", dry_run=True, locked=True)]
    )
    sb = QuotaSync(hub(), [Store(b, "bhs/pod-b")])
    kong(b, KEY, 3)
    kong(c, KEY, 7)
    full(sb, sa, sa)
    assert value(c, KEY) == 7  # untouched
    assert value(a, KEY) == 10  # but its own count is shared


@needs_servers
def test_second_and_minute_counters_stay_local(servers):
    """Short periods end before a sync could share them, so they must not reach the hub."""
    (a, b, _), hub = servers
    sa, sb = (
        QuotaSync(hub(), [Store(a, "rbx/pod-a")]),
        QuotaSync(hub(), [Store(b, "bhs/pod-b")]),
    )
    second = KEY.replace(":month", ":second")
    minute = "ratelimit:a:b:1.2.3.4:1796083200000:minute"
    kong(a, second, 4)
    kong(a, minute, 4)
    full(sa, sb)
    assert value(b, second) is None and value(b, minute) is None


@needs_servers
def test_only_one_pod_writes_a_shared_store(servers):
    """Two pods adding the same difference to one store would count it twice."""
    (a, b, c), hub = servers
    first = QuotaSync(hub(), [Store(a, "rbx/pod-a"), Store(c, "aws", locked=True)])
    second = QuotaSync(hub(), [Store(b, "rbx/pod-b"), Store(c, "aws", locked=True)])
    kong(a, KEY, 2)
    kong(c, KEY, 5)
    full(first)
    pushed, applied = second.sync_store(second.stores[1], full=True)
    assert (pushed, applied) == (0, 0)  # the first sync holds the aws lock
    full(second, first)
    assert value(c, KEY) == 7


@needs_servers
def test_startup_seed_already_includes_counts_only_aws_has(servers):
    """Shared stores are synced before the local one, so the first (seed) cycle
    pushes AWS's counts before pulling into the local store: Kong starts with
    them rather than one cycle later."""
    (a, _, c), hub = servers
    sa = QuotaSync(hub(), [Store(c, "aws", locked=True), Store(a, "rbx/pod-a")])
    kong(c, KEY, 7)
    sa.cycle(full=True)
    assert value(a, KEY) == 7


def drop_incoming(conn):
    """Silently drop every packet that arrives for this connection, ACKs included,
    with a socket filter that accepts nothing (needs no privileges)."""
    sock = socket.socket(fileno=os.dup(conn.fileno()))
    accept_nothing = ctypes.create_string_buffer(struct.pack("HBBI", 0x06, 0, 0, 0))
    program = struct.pack("HP", 1, ctypes.addressof(accept_nothing))
    so_attach_filter = 26
    sock.setsockopt(socket.SOL_SOCKET, so_attach_filter, program)
    return sock


@needs_servers
def test_a_silently_dropped_hub_connection_fails_and_is_replaced(servers, monkeypatch):
    """A dropped hub connection once blocked the sync thread until the liveness
    probe (180 s) restarted the container. It must fail well before that, both when
    a query gets no acknowledgement and when the server went quiet after accepting
    one, and the next cycle must reconnect. Takes about 30 s."""
    import psycopg

    (a, _, _), _ = servers
    dsn = psycopg.conninfo.conninfo_to_dict(PG_DSN)
    monkeypatch.setenv("QUOTA_PG_HOST", dsn["host"])
    monkeypatch.setenv("QUOTA_PG_PORT", dsn.get("port", "5432"))
    monkeypatch.setenv("QUOTA_PG_USER", dsn["user"])
    monkeypatch.setenv("QUOTA_PG_PASSWORD", dsn.get("password", ""))
    monkeypatch.setenv("QUOTA_PG_DATABASE", dsn["dbname"])
    monkeypatch.setenv("QUOTA_PG_SSLMODE", "disable")
    sync = QuotaSync(_env_hub(), [Store(a, "rbx/pod-a")])
    kong(a, KEY, 5)
    assert sync.cycle(full=True)
    waiting = _env_hub()._db()

    with ThreadPoolExecutor() as pool:
        reply = pool.submit(waiting.execute, "SELECT pg_sleep(15)")
        time.sleep(1)  # the server has acknowledged the query
        dropped = [drop_incoming(waiting), drop_incoming(sync.hub.conn)]
        try:
            assert pool.submit(sync.cycle, full=True).result(timeout=60) is False
            with pytest.raises(psycopg.OperationalError):
                reply.result(timeout=10)
        finally:
            for sock in dropped:
                with contextlib.suppress(OSError):  # already disconnected
                    sock.shutdown(socket.SHUT_RDWR)  # end the threads if still blocked
                sock.close()
    assert sync.cycle(full=True)
