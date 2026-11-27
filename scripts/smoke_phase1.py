"""Phase 1 smoke test: pull live rates, persist a snapshot, read it back.

Run from the project root:  python -m scripts.smoke_phase1
"""

from __future__ import annotations

import asyncio
import logging

from macropulse.config import get_settings
from macropulse.database import build_engine, build_sessionmaker, init_db
from macropulse.market_client import (
    MarketClient,
    MarketDataUnavailable,
    load_latest_snapshot,
    save_snapshot,
)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    engine = build_engine(settings.database_url)
    await init_db(engine)
    maker = build_sessionmaker(engine)

    async def loader(base: str):
        async with maker() as s:
            return await load_latest_snapshot(s, base)

    symbols = ["EUR", "GBP", "JPY", "ZAR", "CHF"]  # ECB reference currencies only
    async with MarketClient(settings, fallback_loader=loader) as client:
        try:
            quote = await client.get_latest("USD", symbols)
        except MarketDataUnavailable as exc:
            print(f"FX API unreachable and no snapshot saved yet: {exc.__cause__}")
            await engine.dispose()
            return
        print(f"[{quote.source}] 1 {quote.base} as of {quote.as_of}: {quote.rates}")

        again = await client.get_latest("USD", symbols)
        print(f"second call served from: {again.source}")

        if quote.source == "live":
            async with maker() as s:
                n = await save_snapshot(s, quote)
            print(f"persisted {n} rows to {settings.database_url}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
