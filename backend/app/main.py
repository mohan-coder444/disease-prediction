"""FastAPI application: JSON API + static frontend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .db import init_db
from .routers import history, meta, predict

log = logging.getLogger("dp")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    from .inference import ENGINE

    for name in config.ALL_MODELS:
        if config.model_path(name).exists():
            try:
                ENGINE.load(name)
                log.info("loaded model %s", name)
            except Exception as exc:  # noqa: BLE001 - keep the app up
                log.warning("could not load %s: %s", name, exc)
    log.info("data root: %s", config.DATA_DIR)
    yield


app = FastAPI(
    title="All-in-One Disease Prediction",
    description="Router CNN -> specialist CNN inference over four imaging modalities.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meta.router)
app.include_router(predict.router)
app.include_router(history.router)


@app.get("/api")
def api_root():
    return {"name": "All-in-One Disease Prediction", "docs": "/docs", "health": "/api/health"}


if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
else:  # pragma: no cover - dev fallback

    @app.get("/")
    def missing_frontend():
        return JSONResponse({"detail": f"frontend not found at {config.FRONTEND_DIR}"}, status_code=404)
