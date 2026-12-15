"""Use case: from an uploaded CSV and constraints to an optimal portfolio."""

from __future__ import annotations

from app.config import Settings
from app.domain.estimators import estimate_market
from app.domain.models import OptimizationConstraints, Portfolio
from app.domain.optimizer import PortfolioOptimizer, portfolio_volatility
from app.infrastructure.csv_returns_parser import parse_returns_csv


class PortfolioService:
    def __init__(self, optimizer: PortfolioOptimizer, settings: Settings) -> None:
        self._optimizer = optimizer
        self._settings = settings

    def optimize_from_csv(self, csv_content: bytes, risk_level: float, max_weight: float) -> Portfolio:
        constraints = OptimizationConstraints(risk_level=risk_level, max_weight=max_weight)
        returns = parse_returns_csv(
            csv_content,
            min_observations=self._settings.min_observations,
            max_assets=self._settings.max_assets,
        )
        estimates = estimate_market(returns, self._settings.trading_days_per_year)
        weights = self._optimizer.optimize(estimates, constraints)

        decimals = self._settings.weight_decimals
        return Portfolio(
            weights={ticker: round(float(w), decimals) for ticker, w in zip(returns.tickers, weights, strict=True)},
            expected_return=float(estimates.expected_returns @ weights),
            volatility=portfolio_volatility(weights, estimates.covariance),
        )
