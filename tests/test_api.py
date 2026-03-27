"""Tests for the FastAPI REST API."""

import pytest
import numpy as np
from httpx import ASGITransport, AsyncClient

from drift_detection.api.server import create_app

RNG = np.random.default_rng(42)


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_register_feature(client):
    ref = RNG.normal(0, 1, 500).tolist()
    resp = await client.post("/api/v1/features/register", json={
        "name": "feat_1",
        "reference_data": ref,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["feature"] == "feat_1"
    assert data["reference_size"] == 500


@pytest.mark.asyncio
async def test_status_empty(client):
    resp = await client.get("/api/v1/status")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_ingest_single(client):
    # Register first
    ref = RNG.normal(0, 1, 500).tolist()
    await client.post("/api/v1/features/register", json={
        "name": "f1",
        "reference_data": ref,
    })
    # Ingest one point
    resp = await client.post("/api/v1/ingest", json={"values": {"f1": 1.5}})
    assert resp.status_code == 200
    assert "step" in resp.json()


@pytest.mark.asyncio
async def test_ingest_batch(client):
    ref = RNG.normal(0, 1, 500).tolist()
    await client.post("/api/v1/features/register", json={
        "name": "f2",
        "reference_data": ref,
    })
    batch = RNG.normal(3, 2, 600).tolist()
    resp = await client.post("/api/v1/ingest/batch", json={
        "values": {"f2": batch},
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["ingested"] == 600


@pytest.mark.asyncio
async def test_history(client):
    resp = await client.get("/api/v1/history")
    assert resp.status_code == 200
    assert "results" in resp.json()


@pytest.mark.asyncio
async def test_alerts(client):
    resp = await client.get("/api/v1/alerts")
    assert resp.status_code == 200
    assert "alerts" in resp.json()


@pytest.mark.asyncio
async def test_retrain_signals(client):
    resp = await client.get("/api/v1/retrain-signals")
    assert resp.status_code == 200
    assert "signals" in resp.json()
