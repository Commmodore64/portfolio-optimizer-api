"""Value objects. Each one validates its own invariants when it is built."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.domain.exceptions import (
    InfeasibleConstraintsError,
    InvalidConstraintsError,
    InvalidReturnsDataError,
)

FloatArray = NDArray[np.float64]

# A simple return can never be below -100 %.
_MIN_SIMPLE_RETURN = -1.0
# Daily returns are small numbers; a typical size above this means the file holds prices.
_MAX_TYPICAL_DAILY_RETURN = 0.5


@dataclass(frozen=True)
class ReturnsMatrix:
    """Daily simple returns: one row per date, one column per ticker, no missing values."""

    tickers: tuple[str, ...]
    values: FloatArray

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[0] == 0:
            raise InvalidReturnsDataError("Returns must be a non-empty 2D matrix.")
        if self.values.shape[1] != len(self.tickers):
            raise InvalidReturnsDataError("Number of tickers and columns do not match.")
        if len(set(self.tickers)) != len(self.tickers):
            raise InvalidReturnsDataError("Tickers must be unique.")
        if not np.isfinite(self.values).all():
            raise InvalidReturnsDataError("Returns must be finite numbers.")
        if (self.values < _MIN_SIMPLE_RETURN).any():
            raise InvalidReturnsDataError("A daily return below -1 (-100 %) is not possible.")
        if float(np.median(np.abs(self.values))) > _MAX_TYPICAL_DAILY_RETURN:
            raise InvalidReturnsDataError(
                "Values are too large for daily returns; the file looks like it holds prices."
            )

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def n_observations(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class OptimizationConstraints:
    """User constraints. risk_level is the max annualized volatility (0.15 = 15 %)."""

    risk_level: float
    max_weight: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.risk_level) or self.risk_level <= 0:
            raise InvalidConstraintsError("risk_level must be a positive finite number.")
        if not math.isfinite(self.max_weight) or not 0 < self.max_weight <= 1:
            raise InvalidConstraintsError("max_weight must be in the interval (0, 1].")

    def ensure_budget_is_reachable(self, n_assets: int) -> None:
        """Weights must add up to 1, so n_assets * max_weight has to reach 1."""
        if self.max_weight * n_assets < 1 - 1e-9:
            raise InfeasibleConstraintsError(
                f"max_weight={self.max_weight} is too low for {n_assets} assets: "
                f"the weights cannot add up to 1 (minimum is {1 / n_assets:.4f})."
            )


@dataclass(frozen=True)
class MarketEstimates:
    """Annualized expected returns and covariance matrix of the same assets."""

    expected_returns: FloatArray
    covariance: FloatArray

    def __post_init__(self) -> None:
        n_assets = self.expected_returns.shape[0]
        if self.covariance.shape != (n_assets, n_assets):
            raise InvalidReturnsDataError("Covariance shape does not match the number of assets.")

    @property
    def n_assets(self) -> int:
        return int(self.expected_returns.shape[0])

    def volatility(self, weights: FloatArray) -> float:
        return math.sqrt(max(float(weights @ self.covariance @ weights), 0.0))

    def expected_return(self, weights: FloatArray) -> float:
        return float(self.expected_returns @ weights)


@dataclass(frozen=True)
class Portfolio:
    """Optimization result, weights keyed by ticker."""

    weights: dict[str, float]
    expected_return: float
    volatility: float
