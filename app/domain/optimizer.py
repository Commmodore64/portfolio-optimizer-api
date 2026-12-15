"""Mean-variance (Markowitz) optimizer with a volatility cap and per-asset limits.

Problem solved:

    maximize    mu' w
    subject to  sqrt(w' S w) <= risk_level
                sum(w) = 1
                0 <= w_i <= max_weight

It is convex (linear objective, convex quadratic constraint, box constraints), so the
optimum SLSQP finds is the global one. The solver runs in up to three steps:

1. Without the risk cap the problem is a linear program whose answer is greedy: fill
   the assets with the highest expected return up to max_weight. If that portfolio is
   already within risk_level, it is the exact answer and no solver is needed.
2. Otherwise compute the minimum-variance portfolio. If even that one exceeds
   risk_level, the request is infeasible and the error says the lowest reachable risk.
3. Otherwise maximize return under the cap, starting from the minimum-variance
   portfolio (a feasible starting point).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from app.domain.exceptions import InfeasibleConstraintsError, OptimizationFailedError
from app.domain.models import FloatArray, MarketEstimates, OptimizationConstraints

_TOLERANCE = 1e-12
_MAX_ITERATIONS = 1_000
_RISK_SLACK = 1e-6  # numerical slack when comparing volatilities
_ZERO_WEIGHT = 1e-8  # positions below this are solver noise


class PortfolioOptimizer(Protocol):
    """Port implemented by every optimization model (Markowitz, CVaR, ...)."""

    def optimize(self, estimates: MarketEstimates, constraints: OptimizationConstraints) -> FloatArray: ...


class MeanVarianceOptimizer:
    """Maximum expected return subject to a maximum annualized volatility."""

    def optimize(self, estimates: MarketEstimates, constraints: OptimizationConstraints) -> FloatArray:
        constraints.ensure_budget_is_reachable(estimates.n_assets)

        unconstrained_best = _greedy_max_return(estimates.expected_returns, constraints.max_weight)
        if estimates.volatility(unconstrained_best) <= constraints.risk_level + _RISK_SLACK:
            return unconstrained_best

        bounds = [(0.0, constraints.max_weight)] * estimates.n_assets
        min_variance = _min_variance(estimates, bounds)
        lowest_risk = estimates.volatility(min_variance)
        if lowest_risk > constraints.risk_level + _RISK_SLACK:
            raise InfeasibleConstraintsError(
                f"risk_level={constraints.risk_level} is below the lowest volatility reachable "
                f"with max_weight={constraints.max_weight} ({lowest_risk:.4f} annualized)."
            )
        return _max_return_under_risk(estimates, constraints.risk_level, bounds, start=min_variance)


def _greedy_max_return(expected_returns: FloatArray, max_weight: float) -> FloatArray:
    """Exact solution of max mu'w s.t. sum(w)=1, 0<=w<=max_weight."""
    weights = np.zeros_like(expected_returns)
    remaining = 1.0
    for index in np.argsort(-expected_returns, kind="stable"):
        if remaining <= 0:
            break
        weights[index] = min(max_weight, remaining)
        remaining -= weights[index]
    return weights


def _min_variance(estimates: MarketEstimates, bounds: list[tuple[float, float]]) -> FloatArray:
    covariance = estimates.covariance
    return _solve(
        objective=lambda w: float(w @ covariance @ w),
        gradient=lambda w: 2 * covariance @ w,
        start=np.full(estimates.n_assets, 1.0 / estimates.n_assets),
        bounds=bounds,
        extra_constraints=[],
        step="minimum variance",
    )


def _max_return_under_risk(
    estimates: MarketEstimates,
    risk_level: float,
    bounds: list[tuple[float, float]],
    start: FloatArray,
) -> FloatArray:
    mu, covariance = estimates.expected_returns, estimates.covariance
    max_variance = risk_level**2
    risk_cap = {
        "type": "ineq",
        "fun": lambda w: max_variance - float(w @ covariance @ w),
        "jac": lambda w: -2 * covariance @ w,
    }
    return _solve(
        objective=lambda w: -float(mu @ w),
        gradient=lambda _: -mu,
        start=start,
        bounds=bounds,
        extra_constraints=[risk_cap],
        step="maximum return",
    )


def _solve(
    objective: Callable[[FloatArray], float],
    gradient: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    bounds: list[tuple[float, float]],
    extra_constraints: list[dict[str, object]],
    step: str,
) -> FloatArray:
    budget = {"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: np.ones_like(w)}
    result = minimize(
        fun=objective,
        jac=gradient,
        x0=start,
        bounds=bounds,
        constraints=[budget, *extra_constraints],
        method="SLSQP",
        options={"ftol": _TOLERANCE, "maxiter": _MAX_ITERATIONS},
    )
    if not result.success:
        raise OptimizationFailedError(f"The {step} step did not converge: {result.message}")
    return _remove_solver_noise(np.asarray(result.x, dtype=np.float64))


def _remove_solver_noise(weights: FloatArray) -> FloatArray:
    """Drop tiny negatives and 1e-12 positions, then renormalize to sum 1."""
    cleaned = np.where(weights < _ZERO_WEIGHT, 0.0, weights)
    total = float(cleaned.sum())
    if total <= 0:
        raise OptimizationFailedError("The solver returned an empty portfolio.")
    return cleaned / total
