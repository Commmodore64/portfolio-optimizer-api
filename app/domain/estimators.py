"""Estimation of annualized expected returns and covariance from daily returns."""

from __future__ import annotations

import numpy as np

from app.domain.models import FloatArray, MarketEstimates, ReturnsMatrix


def ledoit_wolf_covariance(returns: FloatArray) -> FloatArray:
    """Ledoit-Wolf shrinkage towards a scaled identity (Ledoit & Wolf, 2004).

    The sample covariance is noisy when there are few dates per asset and can be
    singular; shrinking it gives a well conditioned matrix and more stable weights.
    """
    n_obs, n_assets = returns.shape
    centered = returns - returns.mean(axis=0)
    sample: FloatArray = centered.T @ centered / n_obs
    if n_assets == 1:
        return sample

    target = (np.trace(sample) / n_assets) * np.eye(n_assets)
    distance = float(np.sum((sample - target) ** 2)) / n_assets
    if distance == 0.0:
        return sample

    squared = centered**2
    estimation_error = float(np.sum(squared.T @ squared / n_obs - sample**2)) / (n_assets * n_obs)
    shrinkage = min(estimation_error, distance) / distance
    return shrinkage * target + (1 - shrinkage) * sample


def estimate_market(returns: ReturnsMatrix, periods_per_year: int) -> MarketEstimates:
    """Annualized historical mean and Ledoit-Wolf covariance."""
    expected = returns.values.mean(axis=0) * periods_per_year
    covariance = ledoit_wolf_covariance(returns.values) * periods_per_year
    symmetric = (covariance + covariance.T) / 2  # remove floating point asymmetry
    return MarketEstimates(expected_returns=expected, covariance=symmetric)
