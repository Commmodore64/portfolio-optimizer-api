"""Composition root: the only place that knows which concrete classes are used."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings
from app.domain.optimizer import MeanVarianceOptimizer
from app.infrastructure.csv_returns_parser import CsvReturnsParser
from app.services.portfolio_service import PortfolioService


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache
def get_portfolio_service() -> PortfolioService:
    settings = get_settings()
    parser = CsvReturnsParser(min_observations=settings.min_observations, max_assets=settings.max_assets)
    return PortfolioService(parser=parser, optimizer=MeanVarianceOptimizer(), settings=settings)
