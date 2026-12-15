"""Value objects shared by the domain and the service layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.domain.exceptions import InfeasibleConstraintsError, InvalidReturnsDataError


@dataclass(frozen=True)
class ReturnsMatrix:
    """Daily simple returns: one row per date, one column per ticker."""

    tickers: tuple[str, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise InvalidReturnsDataError("Returns must be a 2D matrix.")
        if self.values.shape[1] != len(self.tickers):
            raise InvalidReturnsDataError("Number of tickers and columns do not match.")
        if len(set(self.tickers)) != len(self.tickers):
            raise InvalidReturnsDataError("Tickers must be unique.")
        if not np.isfinite(self.values).all():
            raise InvalidReturnsDataError("Returns must be finite numbers.")

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def n_observations(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class OptimizationConstraints:
    """User constraints. risk_level is the max annualized volatility (0.15 = 15%)."""

    risk_level: float
    max_weight: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.risk_level) or self.risk_level <= 0:
            raise InfeasibleConstraintsError("risk_level must be a positive number.")
        if not np.isfinite(self.max_weight) or not 0 < self.max_weight <= 1:
            raise InfeasibleConstraintsError("max_weight must be in the interval (0, 1].")

    def check_budget(self, n_assets: int) -> None:
        """Weights must sum to 1, so n * max_weight has to reach 1."""
        if self.max_weight * n_assets < 1 - 1e-9:
            raise InfeasibleConstraintsError(
                f"max_weight={self.max_weight} is too low for {n_assets} assets: "
                f"the weights cannot add up to 1 (minimum is {1 / n_assets:.4f})."
            )


@dataclass(frozen=True)
class MarketEstimates:
    """Annualized expected returns and covariance matrix."""

    expected_returns: NDArray[np.float64]
    covariance: NDArray[np.float64]


@dataclass(frozen=True)
class Portfolio:
    """Optimization result."""

    weights: dict[str, float]
    expected_return: float
    volatility: float
