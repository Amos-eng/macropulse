from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from macropulse.config import Settings
from macropulse.database import build_engine, build_sessionmaker, init_db


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def sleeper() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        fx_api_base_url="https://fx.test",
        base_currency="USD",
        max_retries=3,
        backoff_base_seconds=0.5,
        backoff_max_seconds=8.0,
        breaker_failure_threshold=2,
        breaker_recovery_seconds=30.0,
        cache_ttl_seconds=60.0,
    )


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    eng = build_engine(settings.database_url)
    await init_db(eng)
    yield eng
    await eng.dispose()


@pytest.fixture
def session_maker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return build_sessionmaker(engine)


def frankfurter_ok(rates: dict[str, float] | None = None, base: str = "USD", day: str = "2026-11-26") -> httpx.Response:
    return httpx.Response(
        200,
        json={"amount": 1.0, "base": base, "date": day, "rates": rates or {"EUR": 0.92, "GBP": 0.79, "JPY": 151.2}},
    )


def mock_http(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="https://fx.test", transport=httpx.MockTransport(handler))
