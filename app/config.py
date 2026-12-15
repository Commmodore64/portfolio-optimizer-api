"""Application settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime limits and conventions for the service."""

    trading_days_per_year: int = 252
    min_observations: int = 30
    max_upload_bytes: int = 5 * 1024 * 1024
    max_assets: int = 500
    weight_decimals: int = 6

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            trading_days_per_year=int(os.getenv("TRADING_DAYS_PER_YEAR", cls.trading_days_per_year)),
            min_observations=int(os.getenv("MIN_OBSERVATIONS", cls.min_observations)),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", cls.max_upload_bytes)),
            max_assets=int(os.getenv("MAX_ASSETS", cls.max_assets)),
            weight_decimals=int(os.getenv("WEIGHT_DECIMALS", cls.weight_decimals)),
        )
