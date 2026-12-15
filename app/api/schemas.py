"""Response schemas (documented automatically in /docs)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class OptimizePortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float] = Field(
        description="Weight per ticker. Weights are between 0 and max_weight and add up to 1.",
        examples=[{"SPY US Equity": 0.15, "BIL US Equity": 0.15}],
    )


class ErrorResponse(BaseModel):
    detail: str
