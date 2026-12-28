"""Keep Kong's rate-limit counters in step across stacks, through a Postgres hub.

Each OVH response pod runs a Valkey next to Kong. Kong's ``rate-limiting``
plugins (policy ``redis``, created by sign-up and left unchanged) count there;
Valkey speaks the Redis protocol, and this uses the ``valkey`` client.
This module runs inside ``API.store_sync`` and, every ``QUOTA_SYNC_INTERVAL``
seconds, for each counter store it manages:

1. reads the store's counters (``ratelimit:…:<period start ms>:<period>`` for
   the periods in ``SYNCED_PERIODS``) and how much of each it added itself from
   other members (``R``, kept in the store in ``quotasync:applied:…``);
2. pushes its own count, ``value - R``, to the hub as an absolute number per
   (key, member), merged with ``GREATEST`` so retries never double-count;
3. reads the other members' sum for every key that changed recently, and adds
   the difference to the store in one Lua script per batch, which also updates
   ``R``, sets a TTL on keys that lack one and moves a month counter's expiry
   past the end of its month. Kong's own concurrent increments are never
   overwritten (INCRBY), and re-applying is idempotent.

A member is ``<label>/<store run_id>``: a store that restarts empty becomes a new
member and is reseeded with the others' totals, while its old rows stay as frozen
contributions. Writing to a store not run by this pod (the AWS ElastiCache during
the migration) takes a Postgres advisory lock, and can run in dry-run mode.

Quotas are not critical: every failure is logged and retried, and nothing here
can stop ``store_sync`` copying stores. See the plan in pirate-weather-ovh.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import signal
import threading
import time
import zlib
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

SYNCED_PERIODS = ("month", "day", "hour")
# How long counters live. Kong gives a month counter 30 days from its first
# request, so in a 31-day month it would restart on day 31. The sync keeps it for
# 32 days from the start of its month instead: past the end of any month.
PERIOD_SECONDS = {"month": 32 * 86_400, "day": 86_400, "hour": 3_600}
APPLIED_PREFIX = "quotasync:applied"
BATCH = 500

# KEYS: counters. ARGV: others' totals, then expire-at (epoch s) for each key.
# For each key: R = what this store already added from others (0 if the counter
# is gone, so a recreated counter gets the full total again); INCRBY the
# difference; record R; give the counter (and the R hash) a TTL if it has none.
# A month counter's expiry is always set, because Kong's is too short.
APPLY_LUA = """
local n = #KEYS
for i, key in ipairs(KEYS) do
  local others = tonumber(ARGV[i])
  local expire_at = tonumber(ARGV[n + i])
  local start, period = string.match(key, ":(%d+):(%a+)$")
  local hash = "quotasync:applied:" .. start .. ":" .. period
  local applied = 0
  if redis.call("EXISTS", key) == 1 then
    applied = tonumber(redis.call("HGET", hash, key) or "0")
  end
  local delta = others - applied
  if delta ~= 0 then
    redis.call("INCRBY", key, delta)
  end
  redis.call("HSET", hash, key, others)
  if period == "month" or redis.call("TTL", key) == -1 then
    redis.call("EXPIREAT", key, expire_at)
  end
  if redis.call("TTL", hash) == -1 then
    redis.call("EXPIREAT", hash, expire_at + 86400)
  end
end
return n
"""

PUSH_SQL = """
INSERT INTO quota_counter AS q (key, member, own_total, expires_at, updated_at)
SELECT k, %(member)s, o, e, clock_timestamp()
FROM unnest(%(keys)s::text[], %(own)s::bigint[], %(expires)s::timestamptz[]) AS t(k, o, e)
ON CONFLICT (key, member) DO UPDATE
SET own_total = GREATEST(q.own_total, EXCLUDED.own_total),
    expires_at = GREATEST(q.expires_at, EXCLUDED.expires_at),
    updated_at = CASE WHEN EXCLUDED.own_total > q.own_total
                      THEN clock_timestamp() ELSE q.updated_at END
"""

# Others' totals for keys that changed since %(since)s (or every live key). Month
# rows count until the cleanup deletes them, a day after they expire: rows left by
# a replaced pod that still used Kong's 30 days expire on day 31.
PULL_SQL = """
SELECT key,
       COALESCE(SUM(own_total) FILTER (WHERE member <> %(member)s), 0),
       MAX(expires_at)
FROM quota_counter
WHERE (expires_at > now() OR key LIKE '%%:month') {changed}
GROUP BY key
"""
CHANGED_FILTER = (
    "AND key IN (SELECT key FROM quota_counter WHERE updated_at > %(since)s)"
)
CLEANUP_SQL = "DELETE FROM quota_counter WHERE expires_at < now() - interval '1 day'"


def parse_key(key: str) -> tuple[int, str] | None:
    """(period start ms, period) of a synced counter key, else None. The
    identifier can contain ':' (IPv6), so split from the right."""
    if not key.startswith("ratelimit:"):
        return None
    head, start, period = key.rsplit(":", 2)
    if period not in SYNCED_PERIODS or not start.isdigit() or head.count(":") < 3:
        return None
    return int(start), period


def counter_expiry(key: str, expires: dt.datetime) -> dt.datetime:
    """When a counter expires: ``expires``, except that a month counter's expiry
    depends only on its month, so it is the same in every store and in the hub."""
    start_ms, period = parse_key(key)
    if period != "month":
        return expires
    return dt.datetime.fromtimestamp(start_ms / 1000 + PERIOD_SECONDS["month"], dt.UTC)


def applied_hash(key: str) -> str:
    start, period = key.rsplit(":", 2)[1:]
    return f"{APPLIED_PREFIX}:{start}:{period}"


@dataclass
class Store:
    """A counter store this pod manages, with its member label."""

    client: object  # valkey.Valkey
    label: str
    dry_run: bool = False
    locked: bool = False  # needs the hub advisory lock (stores shared with other pods)
    last_pull: dt.datetime | None = None
    run_id: str | None = None
    _apply = None

    def member(self) -> str:
        run_id = self.client.info("server")["run_id"]
        if self.run_id and run_id != self.run_id:
            logger.warning(
                "%s restarted (run_id changed); syncing as a new member", self.label
            )
            self.last_pull = None  # reseed everything
        self.run_id = run_id
        return f"{self.label}/{run_id[:12]}"

    def counters(self) -> list[str]:
        keys = []
        for raw in self.client.scan_iter(match="ratelimit:*", count=1000):
            key = raw.decode() if isinstance(raw, bytes) else raw
            if parse_key(key):
                keys.append(key)
        return keys

    def read(self, keys: list[str]) -> list[tuple[str, int, int, int]]:
        """(key, own count, ttl seconds, period) for each key still present."""
        out = []
        for i in range(0, len(keys), BATCH):
            chunk = keys[i : i + BATCH]
            pipe = self.client.pipeline(transaction=False)
            for key in chunk:
                pipe.get(key)
                pipe.hget(applied_hash(key), key)
                pipe.ttl(key)
            values = pipe.execute()
            for j, key in enumerate(chunk):
                value, applied, ttl = values[3 * j : 3 * j + 3]
                if value is None:
                    continue
                own = int(value) - int(applied or 0)
                out.append((key, max(own, 0), int(ttl), parse_key(key)[1]))
        return out

    def apply(self, rows: list[tuple[str, int, dt.datetime]]) -> int:
        """Add others' totals to the store. Returns how many keys were sent."""
        if self.dry_run:
            if rows:
                logger.info("%s dry run: would apply %d keys", self.label, len(rows))
            return 0
        if self._apply is None:
            self._apply = self.client.register_script(APPLY_LUA)
        for i in range(0, len(rows), BATCH):
            chunk = rows[i : i + BATCH]
            keys = [key for key, _, _ in chunk]
            args = [others for _, others, _ in chunk] + [
                int(counter_expiry(key, expires).timestamp())
                for key, _, expires in chunk
            ]
            self._apply(keys=keys, args=args)
        return len(rows)


@dataclass
class Hub:
    """The shared Postgres table (``quota_counter``)."""

    connect: object  # () -> psycopg.Connection (autocommit)
    conn: object = None
    held_locks: set = field(default_factory=set)

    def _db(self):
        if self.conn is None or self.conn.closed:
            self.conn = self.connect()
            self.held_locks = set()
        return self.conn

    def reset(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                logger.debug("Closing a broken hub connection failed", exc_info=True)
        self.conn = None
        self.held_locks = set()

    def now(self) -> dt.datetime:
        return self._db().execute("SELECT clock_timestamp()").fetchone()[0]

    def lock(self, name: str) -> bool:
        """Session-level advisory lock, held until the connection drops."""
        if name in self.held_locks:
            return True
        key = zlib.crc32(f"quota:{name}".encode())
        got = (
            self._db().execute("SELECT pg_try_advisory_lock(%s)", (key,)).fetchone()[0]
        )
        if got:
            self.held_locks.add(name)
        return got

    def push(self, member: str, rows: list[tuple[str, int, dt.datetime]]) -> None:
        if not rows:
            return
        self._db().execute(
            PUSH_SQL,
            {
                "member": member,
                "keys": [key for key, _, _ in rows],
                "own": [own for _, own, _ in rows],
                "expires": [expires for _, _, expires in rows],
            },
        )

    def pull(self, member: str, since: dt.datetime | None):
        sql = PULL_SQL.format(changed=CHANGED_FILTER if since else "")
        cur = self._db().execute(sql, {"member": member, "since": since})
        return [(key, int(others), expires) for key, others, expires in cur.fetchall()]

    def cleanup(self) -> int:
        return self._db().execute(CLEANUP_SQL).rowcount


class QuotaSync:
    """One sync loop over the managed stores."""

    def __init__(
        self,
        hub: Hub,
        stores: list[Store],
        *,
        overlap: float = 120,
        full_every: float = 900,
        cleanup_every: float = 86_400,
    ) -> None:
        self.hub = hub
        self.stores = stores
        self.overlap = dt.timedelta(seconds=overlap)
        self.full_every = full_every
        self.cleanup_every = cleanup_every
        self.last_full = 0.0
        self.last_cleanup = 0.0
        self.lock = threading.Lock()

    def sync_store(self, store: Store, *, full: bool) -> tuple[int, int]:
        member = store.member()
        if store.locked and not self.hub.lock(store.label):
            logger.info("%s: another pod holds its lock; skipping", store.label)
            return 0, 0
        started = self.hub.now()
        now = dt.datetime.now(dt.UTC)
        own_rows = [
            (
                key,
                own,
                counter_expiry(
                    key,
                    now
                    + dt.timedelta(seconds=ttl if ttl > 0 else PERIOD_SECONDS[period]),
                ),
            )
            for key, own, ttl, period in store.read(store.counters())
            if own > 0
        ]
        self.hub.push(member, own_rows)
        since = (
            None if full or store.last_pull is None else store.last_pull - self.overlap
        )
        pulled = self.hub.pull(member, since)
        applied = store.apply(pulled)
        store.last_pull = started
        return len(own_rows), applied

    def cycle(self, *, full: bool | None = None) -> bool:
        """Sync every store once; True if all of them succeeded."""
        ok = True
        with self.lock:
            if full is None:
                full = time.monotonic() - self.last_full > self.full_every
            totals = []
            for store in self.stores:
                try:
                    totals.append((store.label, *self.sync_store(store, full=full)))
                except Exception:
                    logger.exception("Quota sync failed for %s", store.label)
                    self.hub.reset()
                    ok = False
            if full:
                self.last_full = time.monotonic()
            if time.monotonic() - self.last_cleanup > self.cleanup_every:
                try:
                    if self.hub.lock("cleanup"):
                        logger.info(
                            "Quota hub: deleted %d expired rows", self.hub.cleanup()
                        )
                    self.last_cleanup = time.monotonic()
                except Exception:
                    logger.exception("Quota hub cleanup failed")
                    self.hub.reset()
            # One line per cycle; the health check looks for "Quota sync ok".
            logger.info(
                "Quota sync %s (%s): %s",
                "ok" if ok else "FAILED",
                "full" if full else "changed",
                ", ".join(f"{label} pushed {p} applied {a}" for label, p, a in totals),
            )
        return ok


def _env_stores(valkey_module) -> list[Store]:
    """The stores this pod manages. Shared stores (AWS) come first, so a cycle
    pushes their counts before it pulls into the local store: the startup seed
    then already includes them."""
    label = f"{os.getenv('QUOTA_STACK', 'local')}/{os.getenv('HOSTNAME', 'pod')}"
    local_url = os.getenv("QUOTA_LOCAL_URL", "redis://127.0.0.1:6379/0")
    stores = []
    aws_url = os.getenv("QUOTA_AWS_URL")
    if aws_url:
        stores.append(
            Store(
                valkey_module.Valkey.from_url(aws_url, socket_timeout=10),
                "aws",
                dry_run=os.getenv("QUOTA_AWS_DRY_RUN", "1") == "1",
                locked=True,
            )
        )
    stores.append(
        Store(valkey_module.Valkey.from_url(local_url, socket_timeout=10), label)
    )
    return stores


def _env_hub() -> Hub:
    import psycopg

    def connect():
        return psycopg.connect(
            host=os.environ["QUOTA_PG_HOST"],
            port=int(os.getenv("QUOTA_PG_PORT", "5432")),
            user=os.environ["QUOTA_PG_USER"],
            password=os.environ["QUOTA_PG_PASSWORD"],
            dbname=os.getenv("QUOTA_PG_DATABASE", "quota"),
            sslmode=os.getenv("QUOTA_PG_SSLMODE", "require"),
            connect_timeout=10,
            autocommit=True,
            # A hung query must not stall the thread past its liveness heartbeat.
            options="-c statement_timeout=20000",
            # Nor must a connection that dies silently. tcp_user_timeout (ms) fails
            # it when sent data isn't acknowledged; keepalives (s) do when it is
            # only waiting for a reply, after the same 30 s: on Linux
            # tcp_user_timeout replaces keepalives_count.
            tcp_user_timeout=30000,
            keepalives_idle=10,
            keepalives_interval=5,
        )

    return Hub(connect)


def _write_marker(path: str | None, text: str = "") -> None:
    """Write a marker or heartbeat file. Never raises: a full or missing
    directory must not end the sync thread (the probe then notices instead)."""
    if not path:
        return
    try:
        with open(path, "w") as fh:
            fh.write(text or str(time.time()))
    except OSError:
        logger.exception("Could not write %s", path)


def start() -> threading.Thread | None:
    """Start the sync thread from ``store_sync`` (when ``QUOTA_SYNC=1``).

    Seeds the local store before writing ``QUOTA_SEED_MARKER`` (the pod's
    startup probe waits for it), but writes the marker after
    ``QUOTA_SEED_DEADLINE`` seconds regardless: quotas fail open, so an
    unreachable hub must not stop the pod from serving.

    After every cycle, successful or not, it rewrites ``QUOTA_HEARTBEAT``. The
    sync container's liveness probe restarts the container when that file goes
    stale, which only happens if this thread has died or hung (a hub outage
    still updates it: restarting can't fix that). Whether cycles succeed is in
    the log ("Quota sync ok" / "Quota sync FAILED") for the health check.
    """
    import valkey

    interval = float(os.getenv("QUOTA_SYNC_INTERVAL", "30"))
    marker = os.getenv("QUOTA_SEED_MARKER")
    heartbeat = os.getenv("QUOTA_HEARTBEAT")
    sync = QuotaSync(_env_hub(), _env_stores(valkey))
    deadline = threading.Timer(
        float(os.getenv("QUOTA_SEED_DEADLINE", "60")), _write_marker, (marker,)
    )
    deadline.daemon = True
    deadline.start()

    def run() -> None:
        try:
            ok = sync.cycle(full=True)
            logger.info("Quota store seeded" if ok else "Quota seed incomplete")
        except Exception:
            logger.exception("Quota seed failed; serving without it")
        deadline.cancel()
        _write_marker(marker)
        _write_marker(heartbeat)
        while True:
            time.sleep(interval)
            try:
                sync.cycle()
            except Exception:
                logger.exception("Quota sync cycle failed")
            _write_marker(heartbeat)

    thread = threading.Thread(target=run, name="quota-sync", daemon=True)
    thread.start()

    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGTERM)

        def on_term(signum, frame):
            # Native sidecars stop after Kong: push Kong's last counts once.
            try:
                sync.cycle(full=False)
            except Exception:
                logger.exception("Final quota sync failed")
            if callable(previous):
                previous(signum, frame)
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, on_term)
    return thread
