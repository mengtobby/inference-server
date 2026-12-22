"""Application lifecycle and common error handling."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from forkserve.engine.core import Engine
from forkserve.engine.errors import (
    CapacityError,
    ForkserveError,
    InvalidRequestError,
    SessionBusyError,
    SessionNotFoundError,
)
from forkserve.engine.loop import EngineThread
from forkserve.engine.types import EngineStats
from forkserve.metrics.metrics import Metrics
from forkserve.metrics.trace import TraceWriter
from forkserve.model.tokenizer import Tokenizer

_LOG = logging.getLogger(__name__)


def error_response(status: int, message: str) -> JSONResponse:
    """Return the error envelope used by OpenAI clients."""
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "param": None,
                "code": None,
            }
        },
    )


def register_handlers(app: FastAPI) -> None:
    """Map client failures and hide unexpected exception details."""

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'][1:]) or 'body'}: {error['msg']}"
            for error in exc.errors()[:3]
        )
        return error_response(400, f"Invalid request. {problems}")

    @app.exception_handler(ForkserveError)
    async def engine_error(request: Request, exc: ForkserveError) -> JSONResponse:
        status = (
            400
            if isinstance(exc, InvalidRequestError)
            else 404
            if isinstance(exc, SessionNotFoundError)
            else 409
            if isinstance(exc, SessionBusyError)
            else 503
            if isinstance(exc, CapacityError)
            else 500
        )
        return error_response(status, str(exc) if status != 500 else "Internal server error")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        _LOG.error("HTTP request failed", exc_info=exc)
        return error_response(500, "Internal server error")


def register_routes(
    app: FastAPI, owner: EngineThread, metrics: Metrics, model_name: str, debug: bool
) -> None:
    """Install operational endpoints for this engine."""

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def scrape() -> Response:
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "forkserve"}],
        }

    if debug:

        @app.post("/debug/check_invariants")
        async def check() -> dict[str, str]:
            await asyncio.wrap_future(owner.call(lambda e: e.check_invariants()))
            return {"status": "ok"}


def create_app(
    engine: Engine,
    tokenizer: Tokenizer,
    model_name: str = "forkserve",
    trace_file: Path | None = None,
) -> FastAPI:
    """Create a server whose lifespan owns the engine thread."""
    metrics = Metrics()
    trace: TraceWriter | None = None
    last_trace = 0

    def on_step(stats: EngineStats) -> None:
        nonlocal last_trace
        metrics.observe_stats(stats)
        if trace is not None and stats.last_step is not None and stats.steps > last_trace:
            trace.write(stats.last_step)
            last_trace = stats.steps

    owner = EngineThread(engine, on_step)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal trace
        trace = TraceWriter(trace_file) if trace_file is not None else None
        owner.start()
        try:
            yield
        finally:
            await asyncio.to_thread(owner.stop)
            if trace is not None:
                trace.close()

    app = FastAPI(lifespan=lifespan)
    app.state.owner, app.state.tokenizer = owner, tokenizer
    app.state.metrics, app.state.model_name = metrics, model_name
    app.state.stop_ids = engine.stop_ids

    register_handlers(app)
    register_routes(app, owner, metrics, model_name, engine.config.debug)

    from forkserve.api.completions import router as completion_router
    from forkserve.api.sessions import router as session_router

    app.include_router(completion_router)
    app.include_router(session_router)
    return app
