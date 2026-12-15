"""Map domain errors to HTTP responses, in one place."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.domain.exceptions import (
    InfeasibleConstraintsError,
    InvalidConstraintsError,
    InvalidReturnsDataError,
    OptimizationFailedError,
    PortfolioError,
)

logger = logging.getLogger(__name__)

_STATUS_BY_ERROR: dict[type[PortfolioError], int] = {
    InvalidReturnsDataError: 400,
    InvalidConstraintsError: 422,
    InfeasibleConstraintsError: 422,
    OptimizationFailedError: 500,
}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(PortfolioError)
    async def _handle_portfolio_error(_: Request, exc: PortfolioError) -> JSONResponse:
        status = _STATUS_BY_ERROR.get(type(exc), 500)
        if status >= 500:
            logger.error("Portfolio optimization failed: %s", exc)
        return JSONResponse(status_code=status, content={"detail": str(exc)})
