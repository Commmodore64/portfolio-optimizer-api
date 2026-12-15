"""Dependency wiring (composition root for the HTTP layer)."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings
from app.domain.optimizer import MeanVarianceOptimizer
from app.services.portfolio_service import PortfolioService


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache
def get_portfolio_service() -> PortfolioService:
    return PortfolioService(optimizer=MeanVarianceOptimizer(), settings=get_settings())
