"""Risk & exposure engine.

Conventions
-----------
* Rates are stored as the FX API returns them: 1 unit of BASE = `rate` units of CCY.
* A holding of `amount` CCY is worth `amount / rate` in BASE.
* The "price" of a currency is its value in BASE: price = 1 / rate. Returns are
  computed on price, so a positive return means that currency gained against BASE.
* Shocks are % changes in a currency's value against BASE: -0.10 means CCY loses
  10% vs BASE (equivalently, its quoted rate rises by 1/0.9 - 1 ≈ 11.1%).
* VaR is reported as a positive number = loss in BASE units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from statistics import NormalDist
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from macropulse.database import Position, RateSnapshot

TRADING_DAYS = 252
EWMA_LAMBDA = 0.94  # RiskMetrics daily decay


# --------------------------------------------------------------------------- errors


class RiskError(Exception):
    """Base error for risk computations."""


class MissingRateError(RiskError):
    pass


class InsufficientHistoryError(RiskError):
    pass


# --------------------------------------------------------------------------- inputs


class HoldingLike(Protocol):
    """Anything with a currency and an amount (ORM Position, pydantic schema, dataclass…)."""

    currency: str
    amount: float


# --------------------------------------------------------------------------- result models


class ExposureRow(BaseModel):
    currency: str
    amount: float
    rate: float
    value_base: float
    weight: float


class VaRResult(BaseModel):
    base: str
    confidence: float
    horizon_days: int
    method: Literal["sample", "ewma"]
    observations: int
    portfolio_value: float
    portfolio_vol_daily: float = Field(description="1-day σ of portfolio P&L, in base units")
    z_score: float
    var: float = Field(description="Loss not exceeded with `confidence` over the horizon")
    var_pct: float
    component_var: dict[str, float] = Field(description="Euler allocation; sums to `var`")


class StressRow(BaseModel):
    currency: str
    shock: float
    value_before: float
    value_after: float
    pnl: float


class StressResult(BaseModel):
    base: str
    scenario: str
    value_before: float
    value_after: float
    pnl: float
    pnl_pct: float
    by_currency: list[StressRow]


# --------------------------------------------------------------------------- exposure


def exposure_frame(holdings: Sequence[HoldingLike], rates: Mapping[str, float], base: str) -> pd.DataFrame:
    """Aggregate holdings by currency and value them in `base`.

    Returns columns: currency, amount, rate, value_base, weight (sorted by |value| desc).
    """
    base = base.upper()
    cols = ["currency", "amount", "rate", "value_base", "weight"]
    if not holdings:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame({"currency": [h.currency.upper() for h in holdings], "amount": [float(h.amount) for h in holdings]})
    df = df.groupby("currency", as_index=False)["amount"].sum()

    rate_map = {k.upper(): float(v) for k, v in rates.items()}
    rate_map[base] = 1.0
    missing = sorted(set(df["currency"]) - set(rate_map))
    if missing:
        raise MissingRateError(f"no {base} rate for: {', '.join(missing)}")

    df["rate"] = df["currency"].map(rate_map)
    df["value_base"] = df["amount"] / df["rate"]
    gross = df["value_base"].abs().sum()
    df["weight"] = df["value_base"].abs() / gross if gross else 0.0
    df = df.sort_values("value_base", key=np.abs, ascending=False, ignore_index=True)
    return df[cols]


def exposure_rows(df: pd.DataFrame) -> list[ExposureRow]:
    return [ExposureRow(**rec) for rec in df.to_dict(orient="records")]


# --------------------------------------------------------------------------- time series


def history_frame(snapshots: Sequence[tuple[date, str, float]]) -> pd.DataFrame:
    """(as_of, quote, rate) tuples → wide DataFrame: DatetimeIndex × currency, values = rate."""
    if not snapshots:
        return pd.DataFrame()
    long = pd.DataFrame(snapshots, columns=["as_of", "quote", "rate"])
    long["as_of"] = pd.to_datetime(long["as_of"])
    wide = long.pivot_table(index="as_of", columns="quote", values="rate", aggfunc="last").sort_index()
    wide.columns.name = None
    return wide


def price_frame(rates: pd.DataFrame) -> pd.DataFrame:
    """Value of 1 unit of each currency in base terms (1 / rate)."""
    return 1.0 / rates


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).iloc[1:]


def rolling_returns(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Simple cumulative return over each trailing `window` observations."""
    return prices.pct_change(periods=window, fill_method=None)


def rolling_volatility(returns: pd.DataFrame, window: int, trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    """Annualised rolling σ of daily log returns."""
    return returns.rolling(window=window, min_periods=window).std(ddof=1) * math.sqrt(trading_days)


def ewma_covariance(returns: pd.DataFrame, lam: float = EWMA_LAMBDA) -> pd.DataFrame:
    """RiskMetrics-style exponentially weighted covariance (zero-mean), newest obs weighted most."""
    x = returns.to_numpy()
    n = len(x)
    weights = (1 - lam) * lam ** np.arange(n - 1, -1, -1)
    weights /= weights.sum()
    cov = (x * weights[:, None]).T @ x
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


# --------------------------------------------------------------------------- VaR


def parametric_var(
    exposure: pd.DataFrame,
    returns: pd.DataFrame,
    base: str,
    confidence: float = 0.99,
    horizon_days: int = 1,
    method: Literal["sample", "ewma"] = "sample",
    min_observations: int = 2,
) -> VaRResult:
    """Variance–covariance (delta-normal) VaR with zero-mean returns and √h scaling.

    σ_p = sqrt(vᵀ Σ v), VaR = z_α · σ_p · √h, component_i = z_α · √h · v_i (Σv)_i / σ_p.
    """
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be in (0.5, 1)")
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    base = base.upper()

    if exposure.empty:
        raise RiskError("portfolio has no positions")

    ccys = list(exposure["currency"])
    values = exposure.set_index("currency")["value_base"].reindex(ccys).to_numpy(dtype=float)

    foreign = [c for c in ccys if c != base]
    missing = [c for c in foreign if c not in returns.columns]
    if missing:
        raise InsufficientHistoryError(f"no return history for: {', '.join(missing)}")

    r = returns[foreign].dropna(how="any") if foreign else pd.DataFrame(index=returns.index)
    if foreign and len(r) < min_observations:
        raise InsufficientHistoryError(f"need >= {min_observations} aligned return observations, have {len(r)}")

    # Full covariance over portfolio currencies; base currency has zero variance.
    cov = pd.DataFrame(0.0, index=ccys, columns=ccys)
    if foreign:
        sub = ewma_covariance(r) if method == "ewma" else r.cov(ddof=1)
        cov.loc[foreign, foreign] = sub.loc[foreign, foreign].to_numpy()
    sigma_mat = cov.to_numpy()

    sigma_v = sigma_mat @ values
    port_var = float(values @ sigma_v)
    sigma_p = math.sqrt(max(port_var, 0.0))
    z = NormalDist().inv_cdf(confidence)
    scale = z * math.sqrt(horizon_days)
    var = scale * sigma_p

    components = (
        {c: float(scale * v * sv / sigma_p) for c, v, sv in zip(ccys, values, sigma_v)}
        if sigma_p > 0
        else {c: 0.0 for c in ccys}
    )
    total = float(values.sum())
    return VaRResult(
        base=base,
        confidence=confidence,
        horizon_days=horizon_days,
        method=method,
        observations=len(r),
        portfolio_value=total,
        portfolio_vol_daily=sigma_p,
        z_score=z,
        var=var,
        var_pct=var / abs(total) if total else 0.0,
        component_var=components,
    )


# --------------------------------------------------------------------------- stress testing

# Illustrative scenarios (shock = % change of CCY value vs base). "*" = default for unlisted currencies.
SCENARIOS: dict[str, dict[str, float]] = {
    "base_rally_10": {"*": 1 / 1.10 - 1},  # base currency strengthens 10% vs everything
    "base_selloff_10": {"*": 1 / 0.90 - 1},  # base currency weakens 10% vs everything
    "em_selloff": {"ZAR": -0.15, "TRY": -0.20, "BRL": -0.12, "MXN": -0.10, "INR": -0.06, "IDR": -0.08},
    "eurozone_stress": {"EUR": -0.12, "GBP": -0.06, "CHF": 0.05, "SEK": -0.08, "PLN": -0.10},
    "risk_off_havens": {"JPY": 0.08, "CHF": 0.06, "AUD": -0.07, "NZD": -0.07, "CAD": -0.04},
}


def stress_test(
    exposure: pd.DataFrame,
    shocks: Mapping[str, float],
    base: str,
    scenario: str = "custom",
) -> StressResult:
    """Revalue the portfolio under instantaneous FX shocks. Base-currency holdings are unaffected."""
    base = base.upper()
    norm = {k.upper(): float(v) for k, v in shocks.items()}
    for k, v in norm.items():
        if v <= -1:
            raise ValueError(f"shock for {k} must be > -100%")
    default = norm.pop("*", 0.0)

    rows: list[StressRow] = []
    for rec in exposure.itertuples(index=False):
        ccy = str(rec.currency)
        shock = 0.0 if ccy == base else norm.get(ccy, default)
        before = float(rec.value_base)
        after = before * (1 + shock)
        rows.append(StressRow(currency=ccy, shock=shock, value_before=before, value_after=after, pnl=after - before))

    before_total = sum(r.value_before for r in rows)
    after_total = sum(r.value_after for r in rows)
    pnl = after_total - before_total
    return StressResult(
        base=base,
        scenario=scenario,
        value_before=before_total,
        value_after=after_total,
        pnl=pnl,
        pnl_pct=pnl / abs(before_total) if before_total else 0.0,
        by_currency=sorted(rows, key=lambda r: r.pnl),
    )


def run_scenario(exposure: pd.DataFrame, name: str, base: str) -> StressResult:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    return stress_test(exposure, SCENARIOS[name], base, scenario=name)


# --------------------------------------------------------------------------- DB loaders


async def load_positions(session: AsyncSession) -> list[Position]:
    return list(await session.scalars(select(Position).order_by(Position.id)))


async def load_rate_history(
    session: AsyncSession,
    base: str,
    currencies: Sequence[str] | None = None,
    lookback_days: int = 365,
    as_of: date | None = None,
) -> pd.DataFrame:
    """Wide rate history (DatetimeIndex × currency) for the last `lookback_days` calendar days."""
    end = as_of or date.today()
    start = end - timedelta(days=lookback_days)
    stmt = select(RateSnapshot.as_of, RateSnapshot.quote, RateSnapshot.rate).where(
        RateSnapshot.base == base.upper(), RateSnapshot.as_of >= start, RateSnapshot.as_of <= end
    )
    if currencies:
        stmt = stmt.where(RateSnapshot.quote.in_([c.upper() for c in currencies]))
    result = await session.execute(stmt)
    return history_frame([tuple(row) for row in result.all()])


async def latest_rates(session: AsyncSession, base: str) -> tuple[date | None, dict[str, float]]:
    """Most recent rate per currency (each currency's own latest day), plus the newest date seen."""
    hist = await load_rate_history(session, base, lookback_days=3650)
    if hist.empty:
        return None, {}
    last = hist.ffill().iloc[-1].dropna()
    return hist.index[-1].date(), {str(k): float(v) for k, v in last.items()}