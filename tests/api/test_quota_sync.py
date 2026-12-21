"""Quota sync helpers that run offline (API.quota_sync). The cross-stack sync
itself is tested against real Valkey and Postgres in tests/integration."""

from types import SimpleNamespace

from API import quota_sync
from API.quota_sync import parse_key

KEY = (
    "ratelimit:00000000-0000-0000-0000-000000000000:00000000-0000-0000-0000-000000000000:"
    "944597ef-1111-2222-3333-444455556666:1796083200000:month"
)


def test_parse_key_keeps_synced_periods_only():
    """Only month/day/hour counters are synced; second and minute limits (bursts,
    per-IP abuse limits) stay per stack. Identifiers can be IPv6 (contain ':')."""
    assert parse_key(KEY) == (1796083200000, "month")
    assert parse_key("ratelimit:a:b:2001:db8::1:1796083200000:hour") == (
        1796083200000,
        "hour",
    )
    assert parse_key(KEY.replace(":month", ":second")) is None
    assert parse_key("ratelimit:a:b:1.2.3.4:1796083200000:minute") is None
    assert parse_key("quotasync:applied:1796083200000:month") is None


def test_shared_aws_store_is_synced_before_the_local_one(monkeypatch):
    """The startup seed is one cycle: syncing the shared AWS store first pushes
    its counts before the local store pulls, so Kong starts with them."""
    fake = SimpleNamespace(
        Valkey=SimpleNamespace(from_url=lambda url, **kw: SimpleNamespace(url=url))
    )
    monkeypatch.setenv("QUOTA_AWS_URL", "redis://127.0.0.1:6380/0")
    stores = quota_sync._env_stores(fake)
    assert stores[0].label == "aws" and stores[0].locked
    assert stores[-1].client.url == "redis://127.0.0.1:6379/0"


def test_a_failed_marker_write_does_not_raise(tmp_path):
    """Marker and heartbeat writes run in the sync thread; an unwritable path must
    be logged, not end the thread (the liveness probe then notices instead)."""
    quota_sync._write_marker(str(tmp_path / "missing-dir" / "heartbeat"))
    quota_sync._write_marker(None)
