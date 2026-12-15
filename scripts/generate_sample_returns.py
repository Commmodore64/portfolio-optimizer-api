"""Generate a synthetic returns CSV with the same layout as Fintual's sample.

Daily returns come from a one-factor model (market + idiosyncratic noise) with
annual drift and volatility per ETF roughly in line with their history. The data
is for testing only; it is not real market data.

Usage: python scripts/generate_sample_returns.py data/sample_returns.csv
"""

from __future__ import annotations

import csv
import sys
from datetime import date, timedelta

import numpy as np

# ticker: (annual drift, annual volatility, market beta)
ASSETS: dict[str, tuple[float, float, float]] = {
    "SPY US Equity": (0.10, 0.16, 1.00),
    "FTEC US Equity": (0.16, 0.24, 1.25),
    "KOMP US Equity": (0.08, 0.26, 1.20),
    "QQQM US Equity": (0.15, 0.22, 1.15),
    "SOXX US Equity": (0.20, 0.33, 1.50),
    "FLCH US Equity": (0.01, 0.28, 0.60),
    "VUG US Equity": (0.14, 0.20, 1.10),
    "IAUM US Equity": (0.09, 0.14, 0.05),
    "FLIN US Equity": (0.09, 0.17, 0.55),
    "XLY US Equity": (0.09, 0.21, 1.10),
    "BIL US Equity": (0.05, 0.005, 0.00),
    "CEMB US Equity": (0.05, 0.06, 0.20),
}
TRADING_DAYS = 252
MARKET_VOL = 0.16


def business_days(start: date, count: int) -> list[date]:
    days, current = [], start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def main(path: str, n_days: int = 650, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    market = rng.normal(0, MARKET_VOL / np.sqrt(TRADING_DAYS), n_days)
    columns = []
    for drift, vol, beta in ASSETS.values():
        idio_vol = np.sqrt(max(vol**2 - (beta * MARKET_VOL) ** 2, (0.2 * vol) ** 2))
        noise = rng.normal(0, idio_vol / np.sqrt(TRADING_DAYS), n_days)
        columns.append(drift / TRADING_DAYS + beta * market + noise)
    returns = np.column_stack(columns)

    dates = business_days(date(2023, 5, 15), n_days + 1)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", *ASSETS])
        writer.writerow([dates[0].isoformat(), *[""] * len(ASSETS)])  # first day has no return
        for day, row in zip(dates[1:], returns, strict=True):
            writer.writerow([day.isoformat(), *(f"{value:.10g}" for value in row)])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample_returns.csv")
