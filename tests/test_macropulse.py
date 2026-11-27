"""MacroPulse test suite. Sections are added phase by phase."""

from __future__ import annotations

import random
from datetime import date

import httpx
import pytest
from sqlalchemy import func, select, text

from macropulse.database import RateSnapshot
from macropulse.market_client import (
    BreakerState,
    MarketClient,
    MarketDataUnavailable,
    RateQuote,
    UpstreamError,
    load_latest_snapshot,
    save_snapshot,
)
from tests.conftest import frankfurter_ok, mock_http

# =============================================================================
# Phase 1 — market_client: retries, backoff, breaker, TTL cache, persistence
# =============================================================================


def make_client(settings, handler, clock, sleeper, fallback_loader=None) -> MarketClient:
    return MarketClient(
        settings,
        http=mock_http(handler),
        clock=clock,
        sleep=sleeper,
        rng=random.Random(42),
        fallback_loader=fallback_loader,
    )


async def test_live_fetch_parses_and_sends_params(settings, clock, sleeper):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return frankfurter_ok()

    client = make_client(settings, handler, clock, sleeper)
    quote = await client.get_latest("usd", ["eur", "gbp", "jpy"])

    assert quote.source == "live"
    assert quote.base == "USD"
    assert quote.as_of == date(2026, 11, 26)
    assert quote.rates["EUR"] == pytest.approx(0.92)
    assert seen[0].url.path == "/latest"
    assert seen[0].url.params["from"] == "USD"
    assert seen[0].url.params["to"] == "EUR,GBP,JPY"


async def test_retries_transient_failures_then_succeeds(settings, clock, sleeper):
    responses = iter([
        httpx.ConnectError("boom"),
        httpx.Response(503),
        frankfurter_ok(),
    ])

    def handler(req: httpx.Request) -> httpx.Response:
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    client = make_client(settings, handler, clock, sleeper)
    quote = await client.get_latest()

    assert quote.source == "live"
    assert client.attempts == 3
    assert len(sleeper.calls) == 2
    # Exponential backoff with equal jitter: delay_n ∈ [0.5, 1.0] * base * 2**n
    assert 0.25 <= sleeper.calls[0] <= 0.5
    assert 0.5 <= sleeper.calls[1] <= 1.0
    assert client.breaker.failures == 0


async def test_timeout_is_retried(settings, clock, sleeper):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=req)
        return frankfurter_ok()

    client = make_client(settings, handler, clock, sleeper)
    assert (await client.get_latest()).source == "live"
    assert calls["n"] == 2


async def test_retry_after_header_is_respected(settings, clock, sleeper):
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), frankfurter_ok()])
    client = make_client(settings, lambda r: next(responses), clock, sleeper)
    await client.get_latest()
    assert sleeper.calls == [3.0]


async def test_non_retryable_4xx_fails_fast_without_tripping_breaker(settings, clock, sleeper):
    client = make_client(settings, lambda r: httpx.Response(404), clock, sleeper)
    with pytest.raises(MarketDataUnavailable) as exc_info:
        await client.get_latest("XXX")
    assert isinstance(exc_info.value.__cause__, UpstreamError)
    assert exc_info.value.__cause__.status == 404
    assert client.attempts == 1
    assert sleeper.calls == []
    assert client.breaker.failures == 0


async def test_malformed_payload_is_treated_as_retryable(settings, clock, sleeper):
    responses = iter([httpx.Response(200, json={"base": "USD"}), frankfurter_ok()])
    client = make_client(settings, lambda r: next(responses), clock, sleeper)
    assert (await client.get_latest()).source == "live"
    assert client.attempts == 2


async def test_exhausted_retries_raise_when_no_fallback(settings, clock, sleeper):
    client = make_client(settings, lambda r: httpx.Response(500), clock, sleeper)
    with pytest.raises(MarketDataUnavailable):
        await client.get_latest()
    assert client.attempts == settings.max_retries + 1
    assert len(sleeper.calls) == settings.max_retries
    assert client.breaker.failures == 1


async def test_ttl_cache_hit_avoids_network_and_expires(settings, clock, sleeper):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return frankfurter_ok()

    client = make_client(settings, handler, clock, sleeper)
    first = await client.get_latest("USD", ["EUR"])
    second = await client.get_latest("USD", ["EUR"])

    assert first.source == "live"
    assert second.source == "cache"
    assert calls["n"] == 1
    assert client.cache.hits == 1

    clock.advance(settings.cache_ttl_seconds + 1)
    third = await client.get_latest("USD", ["EUR"])
    assert third.source == "live"
    assert calls["n"] == 2


async def test_cache_key_distinguishes_symbol_sets(settings, clock, sleeper):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return frankfurter_ok()

    client = make_client(settings, handler, clock, sleeper)
    await client.get_latest("USD", ["EUR", "GBP"])
    await client.get_latest("USD", ["gbp", "eur"])  # same set, different order/case → hit
    await client.get_latest("USD", ["JPY"])  # different set → miss
    assert calls["n"] == 2


async def test_circuit_breaker_opens_and_serves_stale_cache(settings, clock, sleeper):
    healthy = {"on": True}
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return frankfurter_ok() if healthy["on"] else httpx.Response(503)

    client = make_client(settings, handler, clock, sleeper)
    await client.get_latest()  # warm cache
    healthy["on"] = False
    clock.advance(settings.cache_ttl_seconds + 1)  # entry is now stale

    # Two failed calls (threshold=2) trip the breaker; each falls back to stale cache.
    for _ in range(settings.breaker_failure_threshold):
        q = await client.get_latest()
        assert q.source == "fallback"
    assert client.breaker.state is BreakerState.OPEN

    # While open, upstream is not called at all.
    before = calls["n"]
    assert (await client.get_latest()).source == "fallback"
    assert calls["n"] == before

    # After recovery window → half-open → one trial request succeeds → closed.
    healthy["on"] = True
    clock.advance(settings.breaker_recovery_seconds)
    assert client.breaker.state is BreakerState.HALF_OPEN
    assert (await client.get_latest()).source == "live"
    assert client.breaker.state is BreakerState.CLOSED


async def test_half_open_failure_reopens_immediately(settings, clock, sleeper):
    client = make_client(settings, lambda r: httpx.Response(503), clock, sleeper)
    for _ in range(settings.breaker_failure_threshold):
        with pytest.raises(MarketDataUnavailable):
            await client.get_latest()
    clock.advance(settings.breaker_recovery_seconds)
    assert client.breaker.state is BreakerState.HALF_OPEN
    with pytest.raises(MarketDataUnavailable):
        await client.get_latest()
    assert client.breaker.state is BreakerState.OPEN


async def test_save_and_load_snapshot_upserts(session_maker):
    q1 = RateQuote(base="USD", as_of=date(2026, 11, 26), rates={"EUR": 0.92, "GBP": 0.79})
    q2 = RateQuote(base="USD", as_of=date(2026, 11, 26), rates={"EUR": 0.93})  # same day → update
    q3 = RateQuote(base="USD", as_of=date(2026, 11, 27), rates={"EUR": 0.94, "GBP": 0.80})

    async with session_maker() as s:
        assert await save_snapshot(s, q1) == 2
        await save_snapshot(s, q2)
        await save_snapshot(s, q3)
        total = await s.scalar(select(func.count()).select_from(RateSnapshot))
        eur_26 = await s.scalar(
            select(RateSnapshot.rate).where(RateSnapshot.quote == "EUR", RateSnapshot.as_of == date(2026, 11, 26))
        )
        latest = await load_latest_snapshot(s, "usd")

    assert total == 4
    assert eur_26 == pytest.approx(0.93)
    assert latest is not None and latest.as_of == date(2026, 11, 27)
    assert latest.rates == {"EUR": 0.94, "GBP": 0.80}
    assert latest.source == "fallback"


async def test_db_fallback_used_when_upstream_down_and_cache_empty(settings, clock, sleeper, session_maker):
    async with session_maker() as s:
        await save_snapshot(s, RateQuote(base="USD", as_of=date(2026, 11, 20), rates={"EUR": 0.91}))

    async def loader(base: str) -> RateQuote | None:
        async with session_maker() as s:
            return await load_latest_snapshot(s, base)

    client = make_client(settings, lambda r: httpx.Response(502), clock, sleeper, fallback_loader=loader)
    quote = await client.get_latest()
    assert quote.source == "fallback"
    assert quote.rates == {"EUR": 0.91}


async def test_sqlite_runs_in_wal_mode(engine):
    async with engine.connect() as conn:
        mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
    assert mode.lower() == "wal"
