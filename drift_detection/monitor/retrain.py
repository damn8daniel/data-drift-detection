"""Auto-retrain trigger — signals when drift exceeds sustained thresholds."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from drift_detection.config import RetrainConfig
from drift_detection.core.drift_types import DriftResult


@dataclass
class RetrainSignal:
    """Emitted when the system recommends retraining."""

    timestamp: float
    features_drifted: list[str]
    drift_count: int
    window_seconds: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "features_drifted": self.features_drifted,
            "drift_count": self.drift_count,
            "window_seconds": self.window_seconds,
            "message": (
                f"Retrain recommended: {self.drift_count} drift events "
                f"across {len(self.features_drifted)} features in the "
                f"last {self.window_seconds}s."
            ),
        }


class RetrainTrigger:
    """Tracks drift events and emits retrain signals when thresholds are met."""

    def __init__(self, config: RetrainConfig) -> None:
        self.config = config
        self._events: list[tuple[float, str]] = []  # (timestamp, feature)
        self._signals: list[RetrainSignal] = []
        self._callbacks: list[Callable[[RetrainSignal], Awaitable[None] | None]] = []
        self._last_signal_time: float = 0.0

    def on_retrain(self, callback: Callable[[RetrainSignal], Awaitable[None] | None]) -> None:
        self._callbacks.append(callback)

    async def process(self, result: DriftResult) -> RetrainSignal | None:
        """Process a drift result and maybe emit a retrain signal."""
        if not self.config.enabled or not result.is_drifted:
            return None

        now = time.time()
        self._events.append((now, result.feature))

        # Prune old events outside the window
        cutoff = now - self.config.window_seconds
        self._events = [(t, f) for t, f in self._events if t >= cutoff]

        if len(self._events) >= self.config.drift_count_threshold:
            # Cooldown: don't fire more than once per window
            if now - self._last_signal_time < self.config.window_seconds:
                return None

            features = list({f for _, f in self._events})
            signal = RetrainSignal(
                timestamp=now,
                features_drifted=features,
                drift_count=len(self._events),
                window_seconds=self.config.window_seconds,
            )
            self._signals.append(signal)
            self._last_signal_time = now

            for cb in self._callbacks:
                ret = cb(signal)
                if asyncio.iscoroutine(ret):
                    await ret

            # Clear events after signalling
            self._events.clear()
            return signal

        return None

    def get_signals(self, limit: int = 20) -> list[dict[str, Any]]:
        return [s.to_dict() for s in reversed(self._signals[-limit:])]

    @property
    def signal_count(self) -> int:
        return len(self._signals)
