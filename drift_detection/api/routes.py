"""REST API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1", tags=["drift"])


# --- request / response models ---

class IngestRequest(BaseModel):
    """Single observation: feature_name -> value."""
    values: dict[str, float]


class IngestBatchRequest(BaseModel):
    """Batch: feature_name -> list of values."""
    values: dict[str, list[float]]


class RegisterFeatureRequest(BaseModel):
    name: str
    reference_data: list[float]


class AcknowledgeRequest(BaseModel):
    alert_id: int


# --- routes (the actual handlers reference app.state set up in server.py) ---

@router.post("/features/register")
async def register_feature(req: RegisterFeatureRequest) -> dict[str, Any]:
    from drift_detection.api.server import get_processor
    proc = get_processor()
    proc.register_feature(req.name, req.reference_data)
    return {"status": "ok", "feature": req.name, "reference_size": len(req.reference_data)}


@router.post("/ingest")
async def ingest(req: IngestRequest) -> dict[str, Any]:
    from drift_detection.api.server import get_processor, get_alert_manager, get_retrain_trigger, get_db
    proc = get_processor()
    alert_mgr = get_alert_manager()
    retrain = get_retrain_trigger()
    db = get_db()

    results = await proc.ingest(req.values)
    response_results = []
    for r in results:
        rd = r.to_dict()
        await db.save_drift_result(rd)
        alert = await alert_mgr.process(r)
        if alert:
            await db.save_alert(alert.to_dict())
        signal = await retrain.process(r)
        if signal:
            await db.save_retrain_signal(signal.to_dict())
        response_results.append(rd)

    return {"step": proc._step, "results": response_results}


@router.post("/ingest/batch")
async def ingest_batch(req: IngestBatchRequest) -> dict[str, Any]:
    from drift_detection.api.server import get_processor, get_alert_manager, get_retrain_trigger, get_db
    proc = get_processor()
    alert_mgr = get_alert_manager()
    retrain = get_retrain_trigger()
    db = get_db()

    results = await proc.ingest_batch(req.values)
    for r in results:
        rd = r.to_dict()
        await db.save_drift_result(rd)
        alert = await alert_mgr.process(r)
        if alert:
            await db.save_alert(alert.to_dict())
        signal = await retrain.process(r)
        if signal:
            await db.save_retrain_signal(signal.to_dict())

    return {
        "ingested": max(len(v) for v in req.values.values()) if req.values else 0,
        "drift_events": len(results),
        "results": [r.to_dict() for r in results],
    }


@router.get("/status")
async def status() -> dict[str, Any]:
    from drift_detection.api.server import get_processor
    proc = get_processor()
    return {
        "features": proc.feature_names,
        "status": proc.get_feature_status(),
    }


@router.get("/history")
async def history(
    feature: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
) -> dict[str, Any]:
    from drift_detection.api.server import get_db
    db = get_db()
    rows = await db.get_drift_history(feature=feature, limit=limit)
    return {"count": len(rows), "results": rows}


@router.get("/alerts")
async def alerts(limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    from drift_detection.api.server import get_alert_manager
    mgr = get_alert_manager()
    return {"alerts": mgr.get_alerts(limit)}


@router.post("/alerts/acknowledge")
async def acknowledge_alert(req: AcknowledgeRequest) -> dict[str, Any]:
    from drift_detection.api.server import get_alert_manager
    mgr = get_alert_manager()
    ok = mgr.acknowledge(req.alert_id)
    if not ok:
        raise HTTPException(404, "Alert not found")
    return {"status": "acknowledged", "alert_id": req.alert_id}


@router.get("/retrain-signals")
async def retrain_signals(limit: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
    from drift_detection.api.server import get_retrain_trigger
    trigger = get_retrain_trigger()
    return {"signals": trigger.get_signals(limit)}
