"""Synthetic drift demo — generates data, detects drift, produces a report.

Run:
    python examples/synthetic_drift.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drift_detection.config import load_config
from drift_detection.core.drift_types import DriftAnalyzer, DriftResult, DriftType
from drift_detection.core.detectors import ADWINDetector
from drift_detection.core.window import SlidingWindow, ReferenceWindow
from drift_detection.monitor.stream import StreamProcessor
from drift_detection.monitor.alerting import AlertManager, AlertingConfig
from drift_detection.monitor.retrain import RetrainTrigger, RetrainConfig
from drift_detection.visualization.report import generate_report


async def main() -> None:
    rng = np.random.default_rng(42)
    config = load_config()

    print("=" * 60)
    print("  DATA DRIFT DETECTION — Synthetic Demo")
    print("=" * 60)

    # ---- Setup features ----
    features = {
        "age": {"ref_mean": 35, "ref_std": 10, "drift_mean": 45, "drift_std": 15},
        "income": {"ref_mean": 50000, "ref_std": 15000, "drift_mean": 70000, "drift_std": 20000},
        "credit_score": {"ref_mean": 700, "ref_std": 50, "drift_mean": 700, "drift_std": 50},  # No drift
    }

    processor = StreamProcessor(config)
    alert_mgr = AlertManager(AlertingConfig(enabled=True, cooldown_seconds=0))
    retrain_trigger = RetrainTrigger(RetrainConfig(enabled=True, drift_count_threshold=2, window_seconds=9999))

    # Register features with reference data
    for name, params in features.items():
        ref = rng.normal(params["ref_mean"], params["ref_std"], 1000)
        processor.register_feature(name, ref)

    # Wire callbacks
    alerts_fired: list = []
    retrain_signals: list = []

    async def on_drift(result: DriftResult) -> None:
        alert = await alert_mgr.process(result)
        if alert:
            alerts_fired.append(alert)
            print(f"  [ALERT] Feature '{result.feature}': drift detected!")
        signal = await retrain_trigger.process(result)
        if signal:
            retrain_signals.append(signal)
            print(f"  [RETRAIN] Signal: {signal.to_dict()['message']}")

    processor.on_drift(on_drift)

    # ---- Stream data ----
    n_steps = 2000
    drift_start = 1000
    print(f"\nStreaming {n_steps} observations (drift starts at step {drift_start})...\n")

    for i in range(n_steps):
        row: dict[str, float] = {}
        for name, params in features.items():
            if i < drift_start:
                val = rng.normal(params["ref_mean"], params["ref_std"])
            else:
                val = rng.normal(params["drift_mean"], params["drift_std"])
            row[name] = float(val)

        results = await processor.ingest(row)
        for r in results:
            status = "DRIFT" if r.is_drifted else "ok"
            print(f"  Step {i:>4d} | {r.feature:<15s} | {status:<5s} | PSI={r.metrics.get('psi', 0):.4f}  KS_p={r.metrics.get('ks_p_value', 1):.4f}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)

    status = processor.get_feature_status()
    for name, s in status.items():
        latest = s.get("latest_drift", {})
        drift_flag = latest.get("is_drifted", False)
        label = "DRIFTED" if drift_flag else "OK"
        print(f"  {name:<15s} — {label}")

    print(f"\n  Alerts fired: {len(alerts_fired)}")
    print(f"  Retrain signals: {len(retrain_signals)}")

    # ---- Generate Report ----
    print("\nGenerating HTML report...")
    feature_results = {}
    reference_data = {}
    current_data = {}
    for name in features:
        s = status[name]
        if "latest_drift" in s:
            feature_results[name] = s["latest_drift"]
        ref_vals = processor._monitors[name].windows.reference.values
        cur_vals = processor._monitors[name].windows.current.values
        reference_data[name] = ref_vals
        current_data[name] = cur_vals

    report_path = generate_report(feature_results, reference_data, current_data)
    print(f"Report saved to: {report_path}")
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
