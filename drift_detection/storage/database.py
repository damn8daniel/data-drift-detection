"""SQLite storage for drift metrics history."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite


class DriftDatabase:
    """Async SQLite storage backend."""

    def __init__(self, path: str = "drift_metrics.db") -> None:
        self.path = path
        self._db: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._db = await aiosqlite.connect(self.path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._create_tables()

    async def close(self) -> None:
        if self._db:
            await self._db.close()

    async def _create_tables(self) -> None:
        await self._db.executescript("""
            CREATE TABLE IF NOT EXISTS drift_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feature TEXT NOT NULL,
                drift_type TEXT NOT NULL,
                is_drifted INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                metrics TEXT NOT NULL,
                details TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_drift_feature ON drift_results(feature);
            CREATE INDEX IF NOT EXISTS idx_drift_ts ON drift_results(timestamp);

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feature TEXT NOT NULL,
                drift_type TEXT NOT NULL,
                timestamp REAL NOT NULL,
                metrics TEXT NOT NULL,
                acknowledged INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS retrain_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                features_drifted TEXT NOT NULL,
                drift_count INTEGER NOT NULL,
                window_seconds INTEGER NOT NULL
            );
        """)
        await self._db.commit()

    async def save_drift_result(self, result: dict[str, Any]) -> int:
        cursor = await self._db.execute(
            """INSERT INTO drift_results (feature, drift_type, is_drifted, timestamp, metrics, details)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                result["feature"],
                result["drift_type"],
                int(result["is_drifted"]),
                result.get("timestamp", time.time()),
                json.dumps(result.get("metrics", {})),
                json.dumps(result.get("details", {})),
            ),
        )
        await self._db.commit()
        return cursor.lastrowid

    async def save_alert(self, alert: dict[str, Any]) -> int:
        cursor = await self._db.execute(
            """INSERT INTO alerts (feature, drift_type, timestamp, metrics)
               VALUES (?, ?, ?, ?)""",
            (
                alert["feature"],
                alert["drift_type"],
                alert.get("timestamp", time.time()),
                json.dumps(alert.get("metrics", {})),
            ),
        )
        await self._db.commit()
        return cursor.lastrowid

    async def save_retrain_signal(self, signal: dict[str, Any]) -> int:
        cursor = await self._db.execute(
            """INSERT INTO retrain_signals (timestamp, features_drifted, drift_count, window_seconds)
               VALUES (?, ?, ?, ?)""",
            (
                signal["timestamp"],
                json.dumps(signal["features_drifted"]),
                signal["drift_count"],
                signal["window_seconds"],
            ),
        )
        await self._db.commit()
        return cursor.lastrowid

    async def get_drift_history(
        self,
        feature: str | None = None,
        limit: int = 200,
        since: float | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM drift_results"
        params: list[Any] = []
        conditions = []
        if feature:
            conditions.append("feature = ?")
            params.append(feature)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        rows = await self._db.execute_fetchall(query, params)
        return [
            {
                "id": r[0],
                "feature": r[1],
                "drift_type": r[2],
                "is_drifted": bool(r[3]),
                "timestamp": r[4],
                "metrics": json.loads(r[5]),
                "details": json.loads(r[6]),
            }
            for r in rows
        ]

    async def get_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = await self._db.execute_fetchall(
            "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        return [
            {
                "id": r[0],
                "feature": r[1],
                "drift_type": r[2],
                "timestamp": r[3],
                "metrics": json.loads(r[4]),
                "acknowledged": bool(r[5]),
            }
            for r in rows
        ]

    async def get_retrain_signals(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = await self._db.execute_fetchall(
            "SELECT * FROM retrain_signals ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        return [
            {
                "id": r[0],
                "timestamp": r[1],
                "features_drifted": json.loads(r[2]),
                "drift_count": r[3],
                "window_seconds": r[4],
            }
            for r in rows
        ]
