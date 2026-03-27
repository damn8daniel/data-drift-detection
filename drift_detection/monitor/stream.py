"""Stream processor — ingests data points and drives drift analysis."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, Sequence

import numpy as np

from drift_detection.config import Config
from drift_detection.core.detectors import ADWINDetector, CUSUMDetector, PageHinkleyDetector
from drift_detection.core.drift_types import DriftAnalyzer, DriftResult, DriftType
from drift_detection.core.window import FeatureWindows, SlidingWindow


@dataclass
class FeatureMonitor:
    """Holds all state for monitoring a single feature."""

    name: str
    windows: FeatureWindows
    adwin: ADWINDetector
    page_hinkley: PageHinkleyDetector
    cusum: CUSUMDetector
    latest_result: DriftResult | None = None


class StreamProcessor:
    """Central orchestrator: accepts data, checks drift, fires callbacks."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.analyzer = DriftAnalyzer(
            psi_threshold=config.thresholds.psi,
            kl_threshold=config.thresholds.kl_divergence,
            ks_threshold=config.thresholds.ks_statistic,
            chi2_threshold=config.thresholds.chi_square_p_value,
            wasserstein_threshold=config.thresholds.wasserstein,
            js_threshold=config.thresholds.jensen_shannon,
        )
        self._monitors: dict[str, FeatureMonitor] = {}
        self._callbacks: list[Callable[[DriftResult], Awaitable[None] | None]] = []
        self._step = 0

    # ---- public API -------------------------------------------------------

    def register_feature(
        self,
        name: str,
        reference_data: Sequence[float] | np.ndarray,
    ) -> None:
        """Register a feature with its reference (training) distribution."""
        fw = FeatureWindows(name=name)
        fw.set_reference(reference_data)
        fw.current = SlidingWindow(self.config.windows.current_size)
        self._monitors[name] = FeatureMonitor(
            name=name,
            windows=fw,
            adwin=ADWINDetector(delta=self.config.detectors.adwin.delta),
            page_hinkley=PageHinkleyDetector(
                delta=self.config.detectors.page_hinkley.delta,
                threshold=self.config.detectors.page_hinkley.threshold,
            ),
            cusum=CUSUMDetector(
                delta=self.config.detectors.cusum.delta,
                threshold=self.config.detectors.cusum.threshold,
            ),
        )

    def on_drift(self, callback: Callable[[DriftResult], Awaitable[None] | None]) -> None:
        """Register a callback to be called when drift is detected."""
        self._callbacks.append(callback)

    async def ingest(self, feature_values: dict[str, float]) -> list[DriftResult]:
        """Ingest one observation per feature. Returns results for all features."""
        self._step += 1
        results: list[DriftResult] = []

        for name, value in feature_values.items():
            if name not in self._monitors:
                continue
            mon = self._monitors[name]

            # Update windows
            mon.windows.add_current(value)

            # Update online detectors
            mon.adwin.update(value)
            mon.page_hinkley.update(value)
            mon.cusum.update(value)

            # Periodically run full statistical analysis
            if (
                self._step % self.config.windows.slide_step == 0
                and mon.windows.current.is_full
            ):
                result = self.analyzer.analyze_feature_windows(mon.windows)
                # Augment with online detector state
                result.details["online_detectors"] = {
                    "adwin": mon.adwin.state_dict(),
                    "page_hinkley": mon.page_hinkley.state_dict(),
                    "cusum": mon.cusum.state_dict(),
                }
                mon.latest_result = result
                results.append(result)

                if result.is_drifted:
                    for cb in self._callbacks:
                        ret = cb(result)
                        if asyncio.iscoroutine(ret):
                            await ret

        return results

    async def ingest_batch(
        self,
        batch: dict[str, Sequence[float] | np.ndarray],
    ) -> list[DriftResult]:
        """Ingest a batch of values. Keys are feature names, values are arrays."""
        all_results: list[DriftResult] = []
        # Determine batch size from the first feature
        sizes = [len(v) for v in batch.values()]
        if not sizes:
            return all_results
        n = sizes[0]
        for i in range(n):
            row = {name: float(arr[i]) for name, arr in batch.items() if i < len(arr)}
            results = await self.ingest(row)
            all_results.extend(results)
        return all_results

    def get_feature_status(self) -> dict[str, dict[str, Any]]:
        """Get current drift status for all features."""
        status: dict[str, dict[str, Any]] = {}
        for name, mon in self._monitors.items():
            s: dict[str, Any] = {
                "window_size": mon.windows.current.size,
                "reference_size": mon.windows.reference.size,
                "current_mean": mon.windows.current.mean(),
                "reference_mean": mon.windows.reference.mean(),
            }
            if mon.latest_result:
                s["latest_drift"] = mon.latest_result.to_dict()
            s["online_detectors"] = {
                "adwin": mon.adwin.state_dict(),
                "page_hinkley": mon.page_hinkley.state_dict(),
                "cusum": mon.cusum.state_dict(),
            }
            status[name] = s
        return status

    @property
    def feature_names(self) -> list[str]:
        return list(self._monitors.keys())
