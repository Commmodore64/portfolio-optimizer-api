"""Use case: from raw returns data and constraints to an optimal portfolio.

The service depends only on the domain and on two ports (ReturnsParser and
PortfolioOptimizer). Concrete adapters are injected in app/api/dependencies.py.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.config import Settings
from app.domain.estimators import estimate_market
from app.domain.models import FloatArray, OptimizationConstraints, Portfolio, ReturnsMatrix
from app.domain.optimizer import PortfolioOptimizer


class ReturnsParser(Protocol):
    """Port: turns an uploaded file into a validated returns matrix."""

    def parse(self, content: bytes) -> ReturnsMatrix: ...


class PortfolioService:
    def __init__(self, parser: ReturnsParser, optimizer: PortfolioOptimizer, settings: Settings) -> None:
        self._parser = parser
        self._optimizer = optimizer
        self._settings = settings

    def optimize(self, content: bytes, risk_level: float, max_weight: float) -> Portfolio:
        # Validate cheap inputs first, so a bad parameter never pays for parsing the file.
        constraints = OptimizationConstraints(risk_level=risk_level, max_weight=max_weight)
        returns = self._parser.parse(content)
        estimates = estimate_market(returns, self._settings.trading_days_per_year)
        weights = self._optimizer.optimize(estimates, constraints)

        return Portfolio(
            weights=dict(
                zip(returns.tickers, _round_to_unit_sum(weights, self._settings.weight_decimals), strict=True)
            ),
            expected_return=estimates.expected_return(weights),
            volatility=estimates.volatility(weights),
        )


def _round_to_unit_sum(weights: FloatArray, decimals: int) -> list[float]:
    """Round weights and give the rounding residual to the largest one, so they add up to 1."""
    rounded = np.round(weights, decimals)
    largest = int(np.argmax(rounded))
    rounded[largest] = round(rounded[largest] + (1.0 - rounded.sum()), decimals)
    return [float(w) for w in rounded]
