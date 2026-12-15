"""Estimation of expected returns and covariance from daily returns."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from app.domain.models import MarketEstimates, ReturnsMatrix


def ledoit_wolf_covariance(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ledoit-Wolf shrinkage towards a scaled identity (Ledoit & Wolf, 2004).

    The sample covariance is noisy when there are few dates per asset; shrinking it
    gives a well conditioned matrix and more stable weights.
    """
    n_obs, n_assets = returns.shape
    centered = returns - returns.mean(axis=0)
    sample = centered.T @ centered / n_obs
    if n_assets == 1:
        return sample

    mu = np.trace(sample) / n_assets
    target = mu * np.eye(n_assets)
    delta = np.sum((sample - target) ** 2) / n_assets

    squared = centered**2
    beta_bar = np.sum(squared.T @ squared / n_obs - sample**2) / (n_assets * n_obs)
    beta = min(beta_bar, delta)
    shrinkage = 0.0 if delta == 0 else beta / delta
    return shrinkage * target + (1 - shrinkage) * sample


def estimate_market(returns: ReturnsMatrix, periods_per_year: int) -> MarketEstimates:
    """Annualize the historical mean and the shrunk covariance."""
    expected = returns.values.mean(axis=0) * periods_per_year
    covariance = ledoit_wolf_covariance(returns.values) * periods_per_year
    covariance = (covariance + covariance.T) / 2  # guard against numerical asymmetry
    return MarketEstimates(expected_returns=expected, covariance=covariance)
