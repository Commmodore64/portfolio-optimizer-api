"""REST endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import get_portfolio_service, get_settings
from app.api.schemas import ErrorResponse, OptimizePortfolioResponse
from app.config import Settings
from app.services.portfolio_service import PortfolioService

router = APIRouter()


@router.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/optimize-portfolio",
    response_model=OptimizePortfolioResponse,
    responses={
        400: {"model": ErrorResponse, "description": "The CSV cannot be used."},
        413: {"model": ErrorResponse, "description": "The file is too large."},
        422: {"model": ErrorResponse, "description": "Invalid or infeasible constraints."},
    },
    tags=["portfolio"],
    summary="Max-return portfolio under a volatility cap",
)
async def optimize_portfolio(
    file: Annotated[UploadFile, File(description="CSV of daily returns: header = tickers, one row per date.")],
    risk_level: Annotated[float, Form(gt=0, description="Max annualized volatility, e.g. 0.15 = 15%.")],
    max_weight: Annotated[float, Form(gt=0, le=1, description="Max weight per asset, e.g. 0.15.")],
    service: Annotated[PortfolioService, Depends(get_portfolio_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> OptimizePortfolioResponse:
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"File larger than {settings.max_upload_bytes} bytes.")

    # CPU-bound work runs off the event loop.
    portfolio = await run_in_threadpool(service.optimize, content, risk_level, max_weight)
    return OptimizePortfolioResponse(optimal_portfolio=portfolio.weights)
