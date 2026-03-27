"""FastAPI application factory and lifecycle."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from drift_detection.config import Config, load_config
from drift_detection.monitor.alerting import AlertManager
from drift_detection.monitor.retrain import RetrainTrigger
from drift_detection.monitor.stream import StreamProcessor
from drift_detection.storage.database import DriftDatabase
from drift_detection.api.websocket import manager as ws_manager

# Module-level singletons (set during lifespan)
_processor: StreamProcessor | None = None
_alert_manager: AlertManager | None = None
_retrain_trigger: RetrainTrigger | None = None
_db: DriftDatabase | None = None
_config: Config | None = None


def get_processor() -> StreamProcessor:
    assert _processor is not None
    return _processor


def get_alert_manager() -> AlertManager:
    assert _alert_manager is not None
    return _alert_manager


def get_retrain_trigger() -> RetrainTrigger:
    assert _retrain_trigger is not None
    return _retrain_trigger


def get_db() -> DriftDatabase:
    assert _db is not None
    return _db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _processor, _alert_manager, _retrain_trigger, _db, _config

    _config = load_config()
    _db = DriftDatabase(_config.database.path)
    await _db.connect()

    _processor = StreamProcessor(_config)
    _alert_manager = AlertManager(_config.alerting)
    _retrain_trigger = RetrainTrigger(_config.retrain)

    # Wire drift callbacks to broadcast over WebSocket
    async def _ws_broadcast(result: Any) -> None:
        await ws_manager.broadcast({
            "type": "drift_event",
            "data": result.to_dict() if hasattr(result, "to_dict") else result,
        })

    _processor.on_drift(_ws_broadcast)

    yield

    await _db.close()


def create_app(config: Config | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Data Drift Detection Engine",
        version="0.1.0",
        description="Real-time data drift monitoring for ML models",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Import and include routers
    from drift_detection.api.routes import router as api_router
    from drift_detection.api.websocket import router as ws_router

    app.include_router(api_router)
    app.include_router(ws_router)

    # Serve dashboard
    dashboard_dir = Path(__file__).resolve().parent.parent.parent / "dashboard"

    @app.get("/")
    async def serve_dashboard() -> FileResponse:
        return FileResponse(dashboard_dir / "index.html")

    return app
