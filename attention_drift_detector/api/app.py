"""
FastAPI application factory.

Start the local dashboard server:
    uvicorn attention_drift_detector.api.app:app --host 127.0.0.1 --port 8765 --reload

Or via CLI:
    attention-drift-detector serve

Dashboard: http://127.0.0.1:8765/
API docs:  http://127.0.0.1:8765/docs
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .routes.sessions import router as sessions_router
from .stream import router as stream_router

_STATIC = Path(__file__).parent / "static"

app = FastAPI(
    title="Attention Drift Detector API",
    description=(
        "Local REST API for session management and reporting. "
        "All data is stored on-device — nothing leaves your machine."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

# A website you visit can point its own name at this computer and so read your sessions.
# Its requests still carry that name, so only local names are answered. `serve --host`
# adds the address it was given, or "*" for any.
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", *filter(None, [os.environ.get("ATTENTION_ALLOWED_HOST")])],
)

app.include_router(sessions_router)
app.include_router(stream_router)

# Serve static assets (dashboard.html etc.)
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "attention-drift-detector", "version": __version__}


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the live web dashboard at the root URL."""
    return FileResponse(str(_STATIC / "dashboard.html"))
