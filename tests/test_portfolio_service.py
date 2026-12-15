"""The service is tested with fake adapters: it only depends on its ports."""

import numpy as np
import pytest

from app.config import Settings
from app.domain.exceptions import InvalidConstraintsError
from app.domain.models import MarketEstimates, OptimizationConstraints, ReturnsMatrix
from app.services.portfolio_service import PortfolioService, _round_to_unit_sum

RETURNS = ReturnsMatrix(tickers=("A", "B", "C"), values=np.random.default_rng(0).normal(0, 0.01, (50, 3)))


class FakeParser:
    def __init__(self) -> None:
        self.calls = 0

    def parse(self, content: bytes) -> ReturnsMatrix:
        self.calls += 1
        return RETURNS


class FixedOptimizer:
    def optimize(self, estimates: MarketEstimates, constraints: OptimizationConstraints) -> np.ndarray:
        return np.array([1 / 3, 1 / 3, 1 / 3])


def test_service_maps_weights_to_tickers_and_sums_exactly_one() -> None:
    service = PortfolioService(FakeParser(), FixedOptimizer(), Settings(weight_decimals=4))
    portfolio = service.optimize(b"ignored", risk_level=0.2, max_weight=0.5)
    assert list(portfolio.weights) == ["A", "B", "C"]
    assert sum(portfolio.weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert portfolio.volatility > 0


def test_invalid_constraints_fail_before_parsing_the_file() -> None:
    parser = FakeParser()
    service = PortfolioService(parser, FixedOptimizer(), Settings())
    with pytest.raises(InvalidConstraintsError):
        service.optimize(b"ignored", risk_level=-1, max_weight=0.5)
    assert parser.calls == 0


def test_rounding_keeps_the_sum_at_one() -> None:
    rounded = _round_to_unit_sum(np.array([1 / 3, 1 / 3, 1 / 3]), decimals=2)
    assert sum(rounded) == pytest.approx(1.0, abs=1e-12)
