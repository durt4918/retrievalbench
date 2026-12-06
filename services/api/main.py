"""FastAPI application entrypoint and SPA static file serving for RetrievalBench."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from services.api.config import Settings, load_settings
from services.api.routes import router
from services.api.state import load_app_state

logger = logging.getLogger(__name__)

_RESERVED_PREFIXES = ("api", "health", "metrics", "docs", "redoc", "openapi.json")


def _is_reserved_path(path: str) -> bool:
    clean = path.lstrip("/")
    if clean in _RESERVED_PREFIXES:
        return True
    return clean == "api" or clean.startswith("api/")


def _mount_spa(app: FastAPI, web_dist_dir: Path) -> None:
    index_html = web_dist_dir / "index.html"
    if not web_dist_dir.is_dir() or not index_html.is_file():
        return

    resolved_dist = web_dist_dir.resolve()
    assets_dir = web_dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    @app.get("/", include_in_schema=False)
    async def serve_spa_root() -> FileResponse:
        return FileResponse(index_html)

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str) -> FileResponse:
        if _is_reserved_path(full_path):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (resolved_dist / full_path).resolve()
        if candidate.is_relative_to(resolved_dist) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_html)


def create_app(
    settings: Settings | None = None,
    *,
    enable_background_warmup: bool = True,
) -> FastAPI:
    """Create and configure the RetrievalBench FastAPI application."""
    explicit_settings = settings
    mount_settings = explicit_settings or load_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        runtime_settings = explicit_settings or load_settings()
        state = load_app_state(
            runtime_settings,
            is_explicit_settings=explicit_settings is not None,
        )
        app_instance.state.rb_state = state

        stop_event = threading.Event()
        warmup_task: asyncio.Task[None] | None = None

        async def _run_warmup() -> None:
            try:
                await state.warmup_background(stop_event=stop_event)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Background retrieval engine warmup failed")

        if enable_background_warmup:
            loop = asyncio.get_running_loop()

            def _schedule_after_yield() -> None:
                nonlocal warmup_task
                if not stop_event.is_set():
                    warmup_task = loop.create_task(_run_warmup(), name="rb-engine-warmup")

            loop.call_soon(_schedule_after_yield)

        try:
            yield
        finally:
            stop_event.set()
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                with suppress(asyncio.CancelledError):
                    await warmup_task

    application = FastAPI(
        title="RetrievalBench API",
        version="0.1.0",
        description="5-Engine RAG Architecture & Automated Failure-Analysis Lab",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(router)
    _mount_spa(application, mount_settings.web_dist_dir)
    return application


app = create_app()
