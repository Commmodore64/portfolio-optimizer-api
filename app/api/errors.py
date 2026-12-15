"""Map domain errors to HTTP responses."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.domain.exceptions import (
    InfeasibleConstraintsError,
    InvalidReturnsDataError,
    OptimizationFailedError,
)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(InvalidReturnsDataError)
    async def _invalid_data(_: Request, exc: InvalidReturnsDataError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(InfeasibleConstraintsError)
    async def _infeasible(_: Request, exc: InfeasibleConstraintsError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(OptimizationFailedError)
    async def _solver(_: Request, exc: OptimizationFailedError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
