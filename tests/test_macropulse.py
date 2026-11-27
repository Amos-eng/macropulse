"""MacroPulse test suite. Sections are added phase by phase."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date
from statistics import NormalDist

import httpx
import numpy as np
import pandas as pd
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
    save_snapshots,
)
from macropulse.risk_engine import (
    SCENARIOS,
    InsufficientHistoryError,
    MissingRateError,
    ewma_covariance,
    exposure_frame,
    latest_rates,
    load_rate_history,
    log_returns,
    parametric_var,
    price_frame,
    rolling_returns,
    rolling_volatility,
    run_scenario,
    stress_test,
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


# =============================================================================
# Phase 2 — risk_engine: exposure, returns/vol, parametric VaR, stress tests
# =============================================================================

Z99 = NormalDist().inv_cdf(0.99)


@dataclass
class H:
    currency: str
    amount: float


RATES = {"EUR": 0.8, "GBP": 0.5, "JPY": 150.0}


def test_exposure_values_aggregates_and_weights():
    df = exposure_frame([H("eur", 1000), H("USD", 500), H("GBP", 200), H("GBP", 300)], RATES, "USD")
    rows = df.set_index("currency")
    assert rows.loc["EUR", "value_base"] == pytest.approx(1250.0)  # 1000 / 0.8
    assert rows.loc["GBP", "amount"] == pytest.approx(500.0)  # aggregated
    assert rows.loc["GBP", "value_base"] == pytest.approx(1000.0)  # 500 / 0.5
    assert rows.loc["USD", "rate"] == 1.0
    assert df["weight"].sum() == pytest.approx(1.0)
    assert rows.loc["EUR", "weight"] == pytest.approx(1250 / 2750)
    assert list(df["currency"]) == ["EUR", "GBP", "USD"]  # sorted by |value|


def test_exposure_weights_use_gross_for_shorts():
    df = exposure_frame([H("EUR", 800), H("GBP", -250)], RATES, "USD")  # 1000 long, -500 short
    w = df.set_index("currency")["weight"]
    assert w["EUR"] == pytest.approx(1000 / 1500)
    assert w["GBP"] == pytest.approx(500 / 1500)


def test_exposure_missing_rate_raises():
    with pytest.raises(MissingRateError, match="CHF"):
        exposure_frame([H("CHF", 100)], RATES, "USD")


def test_price_and_log_returns_sign_convention():
    rates = pd.DataFrame({"EUR": [0.80, 0.90]}, index=pd.to_datetime(["2026-11-02", "2026-11-03"]))
    prices = price_frame(rates)
    assert prices["EUR"].iloc[0] == pytest.approx(1.25)
    r = log_returns(prices)
    assert len(r) == 1
    # USD/EUR rate rose → EUR weakened → negative return for a EUR holder
    assert r["EUR"].iloc[0] == pytest.approx(math.log(0.80 / 0.90))
    assert r["EUR"].iloc[0] < 0


def test_rolling_returns_and_volatility():
    prices = pd.DataFrame({"X": [100.0, 110.0, 99.0, 108.9]})
    rr = rolling_returns(prices, window=2)
    assert rr["X"].iloc[2] == pytest.approx(99 / 100 - 1)
    assert rr["X"].iloc[3] == pytest.approx(108.9 / 110 - 1)

    rets = pd.DataFrame({"X": [0.01, -0.02, 0.015, 0.005, -0.01]})
    vol = rolling_volatility(rets, window=3, trading_days=252)
    assert vol["X"].iloc[:2].isna().all()
    expected = np.std([0.01, -0.02, 0.015], ddof=1) * math.sqrt(252)
    assert vol["X"].iloc[2] == pytest.approx(expected)


def _returns(data: dict[str, list[float]]) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=len(next(iter(data.values()))), freq="B")
    return pd.DataFrame(data, index=idx)


def test_var_single_currency_closed_form():
    r = [0.004, -0.006, 0.002, -0.001, 0.005, -0.003, 0.001, -0.002]
    exp = exposure_frame([H("EUR", 800)], RATES, "USD")  # value 1000
    res = parametric_var(exp, _returns({"EUR": r}), "USD", confidence=0.99)
    sigma = np.std(r, ddof=1)
    assert res.portfolio_value == pytest.approx(1000)
    assert res.var == pytest.approx(Z99 * 1000 * sigma)
    assert res.var_pct == pytest.approx(Z99 * sigma)
    assert res.observations == len(r)


def test_var_two_currency_matches_matrix_formula_and_components_sum():
    rng = np.random.default_rng(7)
    a = rng.normal(0, 0.006, 120)
    b = 0.6 * a + rng.normal(0, 0.004, 120)
    rets = _returns({"EUR": a, "GBP": b})
    exp = exposure_frame([H("EUR", 800), H("GBP", 250), H("USD", 400)], RATES, "USD")  # 1000, 500, 400

    res = parametric_var(exp, rets, "USD", confidence=0.99, horizon_days=1)

    v = np.array([1000.0, 500.0])
    cov = np.cov(np.vstack([a, b]), ddof=1)
    expected = Z99 * math.sqrt(v @ cov @ v)
    assert res.var == pytest.approx(expected)
    assert sum(res.component_var.values()) == pytest.approx(res.var)
    assert res.component_var["USD"] == 0.0
    # diversification: VaR below sum of standalone VaRs
    standalone = Z99 * (1000 * a.std(ddof=1) + 500 * b.std(ddof=1))
    assert res.var < standalone


def test_var_horizon_scales_with_sqrt_time():
    rets = _returns({"EUR": [0.004, -0.006, 0.002, -0.001, 0.005, -0.003]})
    exp = exposure_frame([H("EUR", 800)], RATES, "USD")
    one = parametric_var(exp, rets, "USD", horizon_days=1)
    ten = parametric_var(exp, rets, "USD", horizon_days=10)
    assert ten.var == pytest.approx(one.var * math.sqrt(10))


def test_var_base_only_portfolio_is_zero():
    exp = exposure_frame([H("USD", 1000)], RATES, "USD")
    res = parametric_var(exp, pd.DataFrame(), "USD")
    assert res.var == 0.0


def test_var_requires_history():
    exp = exposure_frame([H("EUR", 800), H("JPY", 15000)], RATES, "USD")
    with pytest.raises(InsufficientHistoryError, match="JPY"):
        parametric_var(exp, _returns({"EUR": [0.01, 0.02, 0.0]}), "USD")
    with pytest.raises(InsufficientHistoryError):
        parametric_var(exp, _returns({"EUR": [0.01], "JPY": [0.0]}), "USD")


def test_ewma_covariance_matches_manual_weights():
    rets = _returns({"A": [0.01, -0.02, 0.03], "B": [0.0, 0.01, -0.01]})
    lam = 0.94
    w = np.array([lam**2, lam, 1.0]) * (1 - lam)
    w /= w.sum()
    x = rets.to_numpy()
    manual = sum(w[i] * np.outer(x[i], x[i]) for i in range(3))
    np.testing.assert_allclose(ewma_covariance(rets, lam).to_numpy(), manual)

    exp = exposure_frame([H("EUR", 800)], RATES, "USD")
    res = parametric_var(exp, _returns({"EUR": [0.01, -0.02, 0.03]}), "USD", method="ewma")
    assert res.method == "ewma" and res.var > 0


def test_stress_test_math():
    exp = exposure_frame([H("EUR", 800), H("GBP", 250), H("USD", 400)], RATES, "USD")  # 1000, 500, 400
    res = stress_test(exp, {"EUR": -0.10, "GBP": 0.05, "USD": -0.5}, "USD")
    by = {r.currency: r for r in res.by_currency}
    assert by["EUR"].pnl == pytest.approx(-100.0)
    assert by["GBP"].pnl == pytest.approx(25.0)
    assert by["USD"].pnl == 0.0  # base currency never shocked
    assert res.pnl == pytest.approx(-75.0)
    assert res.value_after == pytest.approx(1825.0)
    assert res.pnl_pct == pytest.approx(-75 / 1900)
    assert res.by_currency[0].currency == "EUR"  # worst first


def test_stress_wildcard_and_named_scenario():
    exp = exposure_frame([H("EUR", 800), H("GBP", 250)], RATES, "USD")
    res = stress_test(exp, {"*": -0.2, "GBP": 0.0}, "USD")
    assert res.pnl == pytest.approx(-200.0)

    rally = run_scenario(exp, "base_rally_10", "USD")
    # USD +10% ⇒ every foreign currency worth 1/1.1 of before
    assert rally.value_after == pytest.approx(1500 / 1.1)
    assert rally.pnl_pct == pytest.approx(1 / 1.1 - 1)
    assert set(SCENARIOS) >= {"base_rally_10", "em_selloff"}


def test_stress_rejects_impossible_shock():
    exp = exposure_frame([H("EUR", 800)], RATES, "USD")
    with pytest.raises(ValueError):
        stress_test(exp, {"EUR": -1.0}, "USD")
    with pytest.raises(KeyError):
        run_scenario(exp, "nope", "USD")


async def test_history_backfill_to_var_end_to_end(settings, clock, sleeper, session_maker):
    seen: list[httpx.Request] = []
    series = {
        "amount": 1.0, "base": "USD", "start_date": "2026-11-02", "end_date": "2026-11-06",
        "rates": {
            "2026-11-02": {"EUR": 0.920, "GBP": 0.790},
            "2026-11-03": {"EUR": 0.925, "GBP": 0.788},
            "2026-11-04": {"EUR": 0.918, "GBP": 0.792},
            "2026-11-05": {"EUR": 0.930, "GBP": 0.795},
            "2026-11-06": {"EUR": 0.927, "GBP": 0.791},
        },
    }

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=series)

    client = make_client(settings, handler, clock, sleeper)
    quotes = await client.get_history(date(2026, 11, 2), date(2026, 11, 6), "USD", ["EUR", "GBP"])
    assert seen[0].url.path == "/2026-11-02..2026-11-06"
    assert [q.as_of for q in quotes][0] == date(2026, 11, 2) and len(quotes) == 5

    async with session_maker() as s:
        assert await save_snapshots(s, quotes) == 10
        hist = await load_rate_history(s, "USD", lookback_days=30, as_of=date(2026, 11, 6))
        as_of, latest = await latest_rates(s, "USD")

    assert hist.shape == (5, 2)
    assert as_of == date(2026, 11, 6) and latest["EUR"] == pytest.approx(0.927)

    exp = exposure_frame([H("EUR", 9270), H("GBP", 7910)], latest, "USD")  # ≈ 10k USD each
    res = parametric_var(exp, log_returns(price_frame(hist)), "USD")
    assert res.observations == 4
    assert res.portfolio_value == pytest.approx(20000)
    assert 0 < res.var < res.portfolio_value * 0.05