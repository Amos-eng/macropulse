"""Phase 2 smoke test: backfill 1 year of real FX history, then run the risk engine on a sample book.

Run from the project root:  python -m scripts.smoke_phase2
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from macropulse.config import get_settings
from macropulse.database import build_engine, build_sessionmaker, init_db
from macropulse.market_client import MarketClient, MarketDataError, save_snapshots
from macropulse.risk_engine import (
    exposure_frame,
    latest_rates,
    load_rate_history,
    log_returns,
    parametric_var,
    price_frame,
    rolling_volatility,
    run_scenario,
    stress_test,
)

CURRENCIES = ["EUR", "GBP", "JPY", "ZAR", "CHF"]


@dataclass
class Holding:
    currency: str
    amount: float


SAMPLE_BOOK = [
    Holding("EUR", 250_000),
    Holding("GBP", 120_000),
    Holding("JPY", 30_000_000),
    Holding("ZAR", 2_500_000),
    Holding("USD", 100_000),
]


async def main() -> None:
    settings = get_settings()
    base = settings.base_currency
    engine = build_engine(settings.database_url)
    await init_db(engine)
    maker = build_sessionmaker(engine)

    async with MarketClient(settings) as client:
        try:
            quotes = await client.get_history(date.today() - timedelta(days=365), None, base, CURRENCIES)
        except MarketDataError as exc:
            print(f"history backfill failed: {exc}")
            await engine.dispose()
            return

    async with maker() as s:
        n = await save_snapshots(s, quotes)
        hist = await load_rate_history(s, base, CURRENCIES, lookback_days=365)
        as_of, rates = await latest_rates(s, base)
    print(f"backfilled {len(quotes)} days / {n} rows; latest = {as_of}\n")

    pd.set_option("display.float_format", "{:,.4f}".format)
    exp = exposure_frame(SAMPLE_BOOK, rates, base)
    print(f"=== Exposure ({base}) ===\n{exp.to_string(index=False)}\n")

    rets = log_returns(price_frame(hist))
    vol = rolling_volatility(rets, window=20).iloc[-1].sort_values(ascending=False)
    print(f"=== 20d annualised vol ===\n{vol.to_string()}\n")

    for method in ("sample", "ewma"):
        v = parametric_var(exp, rets, base, confidence=0.99, horizon_days=1, method=method)
        print(f"1d 99% VaR ({method:6}): {v.var:>12,.0f} {base}  ({v.var_pct:.2%} of {v.portfolio_value:,.0f})")
    v10 = parametric_var(exp, rets, base, confidence=0.99, horizon_days=10)
    print(f"10d 99% VaR (sample): {v10.var:>12,.0f} {base}")
    print("component VaR (1d):", {k: round(x) for k, x in parametric_var(exp, rets, base).component_var.items()}, "\n")

    print("=== Stress scenarios ===")
    for name in ("base_rally_10", "em_selloff", "eurozone_stress", "risk_off_havens"):
        r = run_scenario(exp, name, base)
        print(f"{name:18} P&L {r.pnl:>12,.0f} {base}  ({r.pnl_pct:+.2%})")
    custom = stress_test(exp, {"ZAR": -0.25, "EUR": 0.03}, base, scenario="zar_crash")
    print(f"{'zar_crash (custom)':18} P&L {custom.pnl:>12,.0f} {base}  ({custom.pnl_pct:+.2%})")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())