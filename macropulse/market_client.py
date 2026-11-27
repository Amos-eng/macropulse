"""Resilient external FX client.

Layers, from the outside in:
    TTL cache  ->  circuit breaker  ->  retry with exponential backoff  ->  httpx

If the live call path fails (or the breaker is open), the client falls back to
the most recent stale cache entry, then to the latest snapshot persisted in SQLite.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any, Generic, Literal, TypeVar

import httpx
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from macropulse.config import Settings, get_settings
from macropulse.database import RateSnapshot, utcnow

logger = logging.getLogger(__name__)

Clock = Callable[[], float]
Sleeper = Callable[[float], Awaitable[None]]
V = TypeVar("V")
T = TypeVar("T")

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


# --------------------------------------------------------------------------- models


class RateQuote(BaseModel):
    """Normalised FX quote: 1 `base` = rates[ccy] units of ccy."""

    base: str
    as_of: date
    rates: dict[str, float]
    source: Literal["live", "cache", "fallback"] = "live"

    def with_source(self, source: Literal["live", "cache", "fallback"]) -> RateQuote:
        return self.model_copy(update={"source": source})


class _FrankfurterPayload(BaseModel):
    amount: float = 1.0
    base: str
    date: date
    rates: dict[str, float] = Field(min_length=1)

    @field_validator("rates")
    @classmethod
    def _positive(cls, v: dict[str, float]) -> dict[str, float]:
        bad = [k for k, r in v.items() if r <= 0]
        if bad:
            raise ValueError(f"non-positive rates for {bad}")
        return v


# --------------------------------------------------------------------------- errors


class MarketDataError(Exception):
    """Base error for market data problems."""


class UpstreamError(MarketDataError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


class CircuitOpenError(MarketDataError):
    pass


class MarketDataUnavailable(MarketDataError):
    """Live fetch failed and no fallback data exists."""


# --------------------------------------------------------------------------- TTL cache


@dataclass
class _Entry(Generic[V]):
    value: V
    expires_at: float


class TTLCache(Generic[V]):
    """Tiny time-based cache. Expired entries are kept so they can serve as stale fallback."""

    def __init__(self, ttl_seconds: float, clock: Clock = time.monotonic) -> None:
        self.ttl = ttl_seconds
        self._clock = clock
        self._data: dict[object, _Entry[V]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: object) -> V | None:
        entry = self._data.get(key)
        if entry is not None and self._clock() < entry.expires_at:
            self.hits += 1
            return entry.value
        self.misses += 1
        return None

    def get_stale(self, key: object) -> V | None:
        entry = self._data.get(key)
        return entry.value if entry else None

    def set(self, key: object, value: V) -> None:
        self._data[key] = _Entry(value, self._clock() + self.ttl)

    def clear(self) -> None:
        self._data.clear()


# --------------------------------------------------------------------------- circuit breaker


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Classic three-state breaker. Trips after N consecutive failed calls."""

    def __init__(self, failure_threshold: int, recovery_seconds: float, clock: Clock = time.monotonic) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at >= self.recovery_seconds:
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    @property
    def failures(self) -> int:
        return self._failures

    def allow_request(self) -> bool:
        return self.state is not BreakerState.OPEN

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self.state is BreakerState.HALF_OPEN or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()  # (re)open


# --------------------------------------------------------------------------- parsing helpers


class _FrankfurterSeries(BaseModel):
    amount: float = 1.0
    base: str
    start_date: date
    end_date: date
    rates: dict[date, dict[str, float]]


def _parse_latest(data: Any) -> RateQuote:
    p = _FrankfurterPayload.model_validate(data)
    return RateQuote(base=p.base, as_of=p.date, rates=p.rates, source="live")


def _parse_series(data: Any) -> list[RateQuote]:
    p = _FrankfurterSeries.model_validate(data)
    return [
        RateQuote(base=p.base, as_of=day, rates=rates, source="live")
        for day, rates in sorted(p.rates.items())
        if rates
    ]


def _normalise_symbols(base: str, symbols: Sequence[str] | None) -> tuple[str, ...] | None:
    if not symbols:
        return None
    return tuple(sorted({s.upper() for s in symbols if s.upper() != base})) or None


# --------------------------------------------------------------------------- client

FallbackLoader = Callable[[str], Awaitable[RateQuote | None]]


class MarketClient:
    """Fetches live FX rates with timeouts, retries, breaker, TTL cache and fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http: httpx.AsyncClient | None = None,
        fallback_loader: FallbackLoader | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleeper = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        s = self.settings
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            base_url=s.fx_api_base_url,
            timeout=httpx.Timeout(s.http_timeout_seconds),
            follow_redirects=True,
            headers={"User-Agent": "MacroPulse/0.1"},
        )
        self.cache: TTLCache[RateQuote] = TTLCache(s.cache_ttl_seconds, clock)
        self.breaker = CircuitBreaker(s.breaker_failure_threshold, s.breaker_recovery_seconds, clock)
        self._fallback_loader = fallback_loader
        self._sleep = sleep
        self._rng = rng or random.Random()
        self.attempts = 0  # total HTTP attempts, handy for tests/metrics

    async def __aenter__(self) -> MarketClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    # ---- public -----------------------------------------------------------

    async def get_latest(self, base: str | None = None, symbols: Sequence[str] | None = None) -> RateQuote:
        """Latest rates. Served from TTL cache when fresh; falls back to stale/persisted data on outage."""
        base = (base or self.settings.base_currency).upper()
        syms = _normalise_symbols(base, symbols)
        key = ("latest", base, syms)

        cached = self.cache.get(key)
        if cached is not None:
            return cached.with_source("cache")

        params: dict[str, str] = {"from": base}
        if syms:
            params["to"] = ",".join(syms)
        try:
            self._check_breaker()
            quote = await self._fetch_with_retry("/latest", params, _parse_latest)
        except MarketDataError as exc:
            logger.warning("live FX fetch failed (%s); trying fallback", exc)
            return await self._fallback(key, base, exc)

        self.cache.set(key, quote)
        return quote

    async def get_history(
        self,
        start: date,
        end: date | None = None,
        base: str | None = None,
        symbols: Sequence[str] | None = None,
    ) -> list[RateQuote]:
        """Daily rates for [start, end] (business days only). Raises MarketDataError on failure."""
        base = (base or self.settings.base_currency).upper()
        syms = _normalise_symbols(base, symbols)
        if end is not None and end < start:
            raise ValueError("end must be on or after start")
        path = f"/{start.isoformat()}..{end.isoformat() if end else ''}"
        params: dict[str, str] = {"from": base}
        if syms:
            params["to"] = ",".join(syms)
        self._check_breaker()
        return await self._fetch_with_retry(path, params, _parse_series)

    # ---- internals --------------------------------------------------------

    def _check_breaker(self) -> None:
        if not self.breaker.allow_request():
            raise CircuitOpenError("circuit open; skipping upstream call")

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        s = self.settings
        if retry_after is not None:
            return min(retry_after, s.backoff_max_seconds)
        raw = min(s.backoff_max_seconds, s.backoff_base_seconds * (2**attempt))
        return raw * self._rng.uniform(0.5, 1.0)  # "equal jitter"

    async def _fetch_with_retry(self, path: str, params: dict[str, str], parse: Callable[[Any], T]) -> T:
        max_attempts = self.settings.max_retries + 1
        last_exc: UpstreamError | None = None
        for attempt in range(max_attempts):
            try:
                result = await self._fetch_once(path, params, parse)
                self.breaker.record_success()
                return result
            except UpstreamError as exc:
                last_exc = exc
                if not exc.retryable:
                    # Client-side error (bad currency etc.) — not an outage, don't trip breaker.
                    raise
            if attempt < max_attempts - 1:
                delay = self._backoff_delay(attempt, last_exc.retry_after)
                logger.info("retrying FX fetch in %.2fs (attempt %d/%d)", delay, attempt + 2, max_attempts)
                await self._sleep(delay)

        self.breaker.record_failure()
        assert last_exc is not None
        raise last_exc

    async def _fetch_once(self, path: str, params: dict[str, str], parse: Callable[[Any], T]) -> T:
        self.attempts += 1
        try:
            resp = await self._http.get(path, params=params)
        except httpx.TimeoutException as exc:
            raise UpstreamError(f"timeout: {exc!r}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise UpstreamError(f"transport error: {exc!r}", retryable=True) from exc

        if resp.status_code != 200:
            ra = resp.headers.get("Retry-After", "")
            raise UpstreamError(
                f"HTTP {resp.status_code} from FX API",
                retryable=resp.status_code in RETRYABLE_STATUS,
                status=resp.status_code,
                retry_after=float(ra) if ra.replace(".", "", 1).isdigit() else None,
            )

        try:
            return parse(resp.json())
        except ValueError as exc:  # JSON decode or pydantic validation error
            raise UpstreamError(f"malformed payload: {exc}", retryable=True) from exc

    async def _fallback(self, key: object, base: str, cause: Exception) -> RateQuote:
        stale = self.cache.get_stale(key)
        if stale is not None:
            return stale.with_source("fallback")
        if self._fallback_loader is not None:
            persisted = await self._fallback_loader(base)
            if persisted is not None:
                return persisted.with_source("fallback")
        raise MarketDataUnavailable(f"no live or fallback FX data for base {base}") from cause


# --------------------------------------------------------------------------- persistence


_UPSERT_CHUNK = 500  # keeps us well under SQLite's bound-parameter limit


async def save_snapshots(session: AsyncSession, quotes: Sequence[RateQuote]) -> int:
    """Upsert one row per (base, quote, day). Returns rows written."""
    now = utcnow()
    rows = [
        {"base": q.base, "quote": ccy, "rate": rate, "as_of": q.as_of, "fetched_at": now}
        for q in quotes
        for ccy, rate in q.rates.items()
    ]
    for i in range(0, len(rows), _UPSERT_CHUNK):
        stmt = sqlite_insert(RateSnapshot).values(rows[i : i + _UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=["base", "quote", "as_of"],
            set_={"rate": stmt.excluded.rate, "fetched_at": stmt.excluded.fetched_at},
        )
        await session.execute(stmt)
    await session.commit()
    return len(rows)


async def save_snapshot(session: AsyncSession, quote: RateQuote) -> int:
    """Upsert a single quote. Returns rows written."""
    return await save_snapshots(session, [quote])


async def load_latest_snapshot(session: AsyncSession, base: str) -> RateQuote | None:
    """Rebuild the most recent persisted quote for `base` (used as the fallback source)."""
    latest_day = await session.scalar(
        select(func.max(RateSnapshot.as_of)).where(RateSnapshot.base == base.upper())
    )
    if latest_day is None:
        return None
    result = await session.scalars(
        select(RateSnapshot).where(RateSnapshot.base == base.upper(), RateSnapshot.as_of == latest_day)
    )
    rates = {r.quote: r.rate for r in result}
    return RateQuote(base=base.upper(), as_of=latest_day, rates=rates, source="fallback")