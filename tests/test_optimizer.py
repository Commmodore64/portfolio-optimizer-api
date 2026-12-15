import numpy as np
import pytest

from app.domain.estimators import ledoit_wolf_covariance
from app.domain.exceptions import InfeasibleConstraintsError
from app.domain.models import MarketEstimates, OptimizationConstraints
from app.domain.optimizer import MeanVarianceOptimizer, portfolio_volatility

MU = np.array([0.04, 0.08, 0.12, 0.20])
VOLS = np.array([0.02, 0.10, 0.18, 0.35])
CORR = np.array(
    [
        [1.0, 0.1, 0.1, 0.0],
        [0.1, 1.0, 0.5, 0.4],
        [0.1, 0.5, 1.0, 0.6],
        [0.0, 0.4, 0.6, 1.0],
    ]
)
ESTIMATES = MarketEstimates(expected_returns=MU, covariance=np.outer(VOLS, VOLS) * CORR)
OPTIMIZER = MeanVarianceOptimizer()


@pytest.mark.parametrize("risk_level,max_weight", [(0.05, 0.6), (0.10, 0.5), (0.20, 0.4), (1.0, 0.3)])
def test_weights_respect_every_constraint(risk_level: float, max_weight: float) -> None:
    w = OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk_level, max_weight))
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert (w <= max_weight + 1e-7).all()
    assert portfolio_volatility(w, ESTIMATES.covariance) <= risk_level + 1e-5


def test_more_risk_never_lowers_expected_return() -> None:
    returns = [
        MU @ OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk, 0.5)) for risk in (0.06, 0.08, 0.12, 0.2, 0.3)
    ]
    assert all(b >= a - 1e-6 for a, b in zip(returns, returns[1:], strict=False))


def test_loose_risk_puts_max_weight_on_best_assets() -> None:
    w = OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk_level=10.0, max_weight=0.5))
    np.testing.assert_allclose(w, [0.0, 0.0, 0.5, 0.5], atol=1e-6)


def test_risk_below_minimum_volatility_is_infeasible() -> None:
    with pytest.raises(InfeasibleConstraintsError, match="lowest volatility"):
        OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk_level=0.001, max_weight=0.3))


def test_max_weight_too_small_for_universe_is_infeasible() -> None:
    with pytest.raises(InfeasibleConstraintsError, match="cannot add up to 1"):
        OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk_level=1.0, max_weight=0.2))


@pytest.mark.parametrize("risk_level,max_weight", [(0, 0.5), (-1, 0.5), (0.1, 0), (0.1, 1.5)])
def test_invalid_constraints_are_rejected(risk_level: float, max_weight: float) -> None:
    with pytest.raises(InfeasibleConstraintsError):
        OptimizationConstraints(risk_level, max_weight)


def test_ledoit_wolf_is_symmetric_positive_definite() -> None:
    returns = np.random.default_rng(1).normal(0, 0.01, (60, 40))  # few dates, many assets
    cov = ledoit_wolf_covariance(returns)
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
