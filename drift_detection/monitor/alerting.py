"""Alerting — configurable rules, webhook dispatch, in-memory log."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from drift_detection.config import AlertingConfig
from drift_detection.core.drift_types import DriftResult


@dataclass
class Alert:
    id: int
    drift_result: DriftResult
    timestamp: float = field(default_factory=time.time)
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "feature": self.drift_result.feature,
            "drift_type": self.drift_result.drift_type.value,
            "metrics": self.drift_result.metrics,
            "timestamp": self.timestamp,
            "acknowledged": self.acknowledged,
        }


class AlertManager:
    """Manages alerts: deduplication, cooldown, webhook dispatch."""

    def __init__(self, config: AlertingConfig) -> None:
        self.config = config
        self._alerts: list[Alert] = []
        self._last_alert_time: dict[str, float] = {}
        self._counter = 0
        self._listeners: list[asyncio.Queue] = []

    def subscribe(self) -> asyncio.Queue:
        """Get a queue that receives Alert objects in real time."""
        q: asyncio.Queue = asyncio.Queue()
        self._listeners.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._listeners:
            self._listeners.remove(q)

    async def process(self, result: DriftResult) -> Alert | None:
        """Process a drift result and maybe fire an alert."""
        if not self.config.enabled:
            return None
        if not result.is_drifted:
            return None

        # Cooldown check
        now = time.time()
        last = self._last_alert_time.get(result.feature, 0.0)
        if now - last < self.config.cooldown_seconds:
            return None

        self._counter += 1
        alert = Alert(id=self._counter, drift_result=result)
        self._alerts.append(alert)
        self._last_alert_time[result.feature] = now

        # Notify real-time listeners
        for q in self._listeners:
            try:
                q.put_nowait(alert)
            except asyncio.QueueFull:
                pass

        # Dispatch webhooks (fire-and-forget)
        if self.config.webhooks:
            asyncio.create_task(self._dispatch_webhooks(alert))

        return alert

    async def _dispatch_webhooks(self, alert: Alert) -> None:
        payload = json.dumps(alert.to_dict(), default=str)
        async with httpx.AsyncClient(timeout=10) as client:
            for hook in self.config.webhooks:
                url = hook.get("url", "")
                method = hook.get("method", "POST").upper()
                try:
                    if method == "POST":
                        await client.post(
                            url,
                            content=payload,
                            headers={"Content-Type": "application/json"},
                        )
                except Exception:
                    pass  # Best-effort delivery

    def get_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        return [a.to_dict() for a in reversed(self._alerts[-limit:])]

    def acknowledge(self, alert_id: int) -> bool:
        for a in self._alerts:
            if a.id == alert_id:
                a.acknowledged = True
                return True
        return False

    @property
    def alert_count(self) -> int:
        return len(self._alerts)
