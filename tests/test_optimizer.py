import numpy as np
import pytest

from app.domain.estimators import ledoit_wolf_covariance
from app.domain.exceptions import InfeasibleConstraintsError, InvalidConstraintsError
from app.domain.models import MarketEstimates, OptimizationConstraints
from app.domain.optimizer import MeanVarianceOptimizer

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


def _optimize(risk_level: float, max_weight: float) -> np.ndarray:
    return OPTIMIZER.optimize(ESTIMATES, OptimizationConstraints(risk_level, max_weight))


@pytest.mark.parametrize("risk_level,max_weight", [(0.06, 0.6), (0.10, 0.5), (0.20, 0.4), (1.0, 0.3)])
def test_weights_respect_every_constraint(risk_level: float, max_weight: float) -> None:
    w = _optimize(risk_level, max_weight)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert (w <= max_weight + 1e-7).all()
    assert ESTIMATES.volatility(w) <= risk_level + 1e-5


def test_binding_risk_cap_is_used_fully() -> None:
    """When risk is the active limit, the optimum sits on the cap (efficient frontier)."""
    w = _optimize(risk_level=0.10, max_weight=0.6)
    assert ESTIMATES.volatility(w) == pytest.approx(0.10, abs=1e-4)


def test_more_risk_never_lowers_expected_return() -> None:
    returns = [ESTIMATES.expected_return(_optimize(risk, 0.5)) for risk in (0.06, 0.08, 0.12, 0.2, 0.3)]
    assert all(b >= a - 1e-6 for a, b in zip(returns, returns[1:], strict=False))


def test_non_binding_risk_returns_the_exact_greedy_portfolio() -> None:
    w = _optimize(risk_level=10.0, max_weight=0.3)
    np.testing.assert_allclose(w, [0.1, 0.3, 0.3, 0.3])  # best three at the cap, rest to the 4th best


def test_single_asset_gets_everything() -> None:
    estimates = MarketEstimates(expected_returns=np.array([0.05]), covariance=np.array([[0.04]]))
    w = OPTIMIZER.optimize(estimates, OptimizationConstraints(risk_level=0.5, max_weight=1.0))
    np.testing.assert_allclose(w, [1.0])


def test_risk_below_minimum_volatility_is_infeasible() -> None:
    with pytest.raises(InfeasibleConstraintsError, match="lowest volatility"):
        _optimize(risk_level=0.001, max_weight=0.3)


def test_max_weight_too_small_for_universe_is_infeasible() -> None:
    with pytest.raises(InfeasibleConstraintsError, match="cannot add up to 1"):
        _optimize(risk_level=1.0, max_weight=0.2)


@pytest.mark.parametrize(
    "risk_level,max_weight",
    [(0, 0.5), (-1, 0.5), (float("nan"), 0.5), (float("inf"), 0.5), (0.1, 0), (0.1, 1.5), (0.1, float("nan"))],
)
def test_invalid_constraints_are_rejected(risk_level: float, max_weight: float) -> None:
    with pytest.raises(InvalidConstraintsError):
        OptimizationConstraints(risk_level, max_weight)


def test_ledoit_wolf_is_symmetric_positive_definite_with_few_dates() -> None:
    returns = np.random.default_rng(1).normal(0, 0.01, (60, 40))  # fewer dates than 2x assets
    cov = ledoit_wolf_covariance(returns)
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_ledoit_wolf_handles_a_constant_asset() -> None:
    rng = np.random.default_rng(2)
    returns = np.column_stack([rng.normal(0, 0.01, 100), np.zeros(100)])  # e.g. cash with 0 return
    cov = ledoit_wolf_covariance(returns)
    assert np.isfinite(cov).all()
    assert np.linalg.eigvalsh(cov).min() > 0
