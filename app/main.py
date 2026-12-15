"""ASGI entrypoint. Vercel and uvicorn load `app` from this module."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api.errors import register_error_handlers
from app.api.routes import router


def create_app() -> FastAPI:
    application = FastAPI(
        title="Portfolio Optimizer",
        description=(
            "Markowitz mean-variance optimization: maximum expected return "
            "with an annualized volatility cap and a maximum weight per asset."
        ),
        version="1.0.0",
    )
    application.include_router(router)
    register_error_handlers(application)

    @application.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return application


app = create_app()
