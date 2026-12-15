"""Mean-variance (Markowitz) optimizer with a volatility cap and per-asset limits.

Problem solved:

    maximize    mu' w
    subject to  sqrt(w' S w) <= risk_level
                sum(w) = 1
                0 <= w_i <= max_weight

It is convex (linear objective, convex quadratic constraint, box constraints), so
the local optimum found by SLSQP is the global one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from app.domain.exceptions import InfeasibleConstraintsError, OptimizationFailedError
from app.domain.models import MarketEstimates, OptimizationConstraints

Weights = NDArray[np.float64]

_TOLERANCE = 1e-10
_MAX_ITERATIONS = 1_000
_RISK_SLACK = 1e-6


class PortfolioOptimizer(Protocol):
    """Port implemented by every optimization model."""

    def optimize(self, estimates: MarketEstimates, constraints: OptimizationConstraints) -> Weights: ...


class MeanVarianceOptimizer:
    """Max expected return subject to a maximum annualized volatility."""

    def optimize(self, estimates: MarketEstimates, constraints: OptimizationConstraints) -> Weights:
        n_assets = estimates.expected_returns.size
        constraints.check_budget(n_assets)
        bounds = [(0.0, constraints.max_weight)] * n_assets

        min_variance = self._min_variance(estimates.covariance, bounds)
        min_vol = _volatility(min_variance, estimates.covariance)
        if min_vol > constraints.risk_level + _RISK_SLACK:
            raise InfeasibleConstraintsError(
                f"risk_level={constraints.risk_level} is below the lowest volatility "
                f"reachable with max_weight={constraints.max_weight} "
                f"({min_vol:.4f} annualized)."
            )
        return self._max_return(estimates, constraints.risk_level, bounds, min_variance)

    @staticmethod
    def _min_variance(covariance: NDArray[np.float64], bounds: list[tuple[float, float]]) -> Weights:
        n_assets = covariance.shape[0]
        result = minimize(
            fun=lambda w: float(w @ covariance @ w),
            jac=lambda w: 2 * covariance @ w,
            x0=_feasible_start(n_assets, bounds[0][1]),
            bounds=bounds,
            constraints=[_budget_constraint()],
            method="SLSQP",
            options={"ftol": _TOLERANCE, "maxiter": _MAX_ITERATIONS},
        )
        if not result.success:
            raise OptimizationFailedError(f"Minimum variance step failed: {result.message}")
        return _clean(result.x)

    @staticmethod
    def _max_return(
        estimates: MarketEstimates,
        risk_level: float,
        bounds: list[tuple[float, float]],
        start: Weights,
    ) -> Weights:
        mu, cov = estimates.expected_returns, estimates.covariance
        max_variance = risk_level**2
        risk_constraint = {
            "type": "ineq",
            "fun": lambda w: max_variance - float(w @ cov @ w),
            "jac": lambda w: -2 * cov @ w,
        }
        result = minimize(
            fun=lambda w: -float(mu @ w),
            jac=lambda _: -mu,
            x0=start,
            bounds=bounds,
            constraints=[_budget_constraint(), risk_constraint],
            method="SLSQP",
            options={"ftol": _TOLERANCE, "maxiter": _MAX_ITERATIONS},
        )
        if not result.success:
            raise OptimizationFailedError(f"Max return step failed: {result.message}")
        return _clean(result.x)


def _budget_constraint() -> dict[str, object]:
    return {"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: np.ones_like(w)}


def _feasible_start(n_assets: int, max_weight: float) -> Weights:
    return np.full(n_assets, min(1.0 / n_assets, max_weight))


def _volatility(weights: Weights, covariance: NDArray[np.float64]) -> float:
    return float(np.sqrt(max(weights @ covariance @ weights, 0.0)))


def _clean(weights: Weights) -> Weights:
    """Remove solver noise (tiny negatives, 1e-12 positions) and renormalize."""
    clipped = np.clip(weights, 0.0, None)
    clipped[clipped < 1e-8] = 0.0
    return clipped / clipped.sum()


def portfolio_volatility(weights: Weights, covariance: NDArray[np.float64]) -> float:
    return _volatility(weights, covariance)
