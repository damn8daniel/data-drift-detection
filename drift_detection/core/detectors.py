"""Online change-point detectors: ADWIN, Page-Hinkley, CUSUM."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# ADWIN (ADaptive WINdowing)
# ---------------------------------------------------------------------------

class ADWINDetector:
    """ADWIN change detector.

    Maintains a variable-length window of recent values.  When the means
    of two sub-windows differ by more than a statistically-significant
    amount (controlled by *delta*), the older portion is dropped and a
    drift is signalled.

    Reference: Bifet & Gavalda, "Learning from Time-Changing Data with
    Adaptive Windowing", SDM 2007.
    """

    def __init__(self, delta: float = 0.002) -> None:
        self.delta = delta
        self._window: list[float] = []
        self._total: float = 0.0
        self._variance: float = 0.0
        self._width: int = 0
        self.drift_detected: bool = False

    @property
    def mean(self) -> float:
        return self._total / self._width if self._width else 0.0

    def update(self, value: float) -> bool:
        """Add a new observation. Returns True if drift detected."""
        self._window.append(value)
        self._width += 1
        self._total += value
        self.drift_detected = False

        if self._width < 10:
            return False

        # Check all possible cuts (simplified — check O(log n) cuts)
        found_cut = False
        step = max(1, self._width // 20)
        for i in range(step, self._width - step, step):
            left = self._window[:i]
            right = self._window[i:]
            n0, n1 = len(left), len(right)
            if n0 < 5 or n1 < 5:
                continue
            mu0 = sum(left) / n0
            mu1 = sum(right) / n1
            n = n0 + n1
            m = 1.0 / n0 + 1.0 / n1
            # Hoeffding-style bound
            eps = math.sqrt(0.5 * m * math.log(4.0 / self.delta))
            if abs(mu0 - mu1) >= eps:
                # Drop the older portion
                self._window = right
                self._total = sum(right)
                self._width = n1
                found_cut = True
                self.drift_detected = True
                break

        return self.drift_detected

    def reset(self) -> None:
        self._window.clear()
        self._total = 0.0
        self._width = 0
        self.drift_detected = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "detector": "adwin",
            "delta": self.delta,
            "width": self._width,
            "mean": self.mean,
            "drift_detected": self.drift_detected,
        }


# ---------------------------------------------------------------------------
# Page-Hinkley Test
# ---------------------------------------------------------------------------

class PageHinkleyDetector:
    """Page-Hinkley change detector for detecting an increase in the mean.

    Tracks the cumulative sum of deviations from the running mean.
    When the difference between the maximum cumulative sum and the
    current value exceeds `threshold`, drift is signalled.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 50.0) -> None:
        self.delta = delta
        self.threshold = threshold
        self._n: int = 0
        self._sum: float = 0.0
        self._cumulative: float = 0.0
        self._min_cumulative: float = float("inf")
        self.drift_detected: bool = False

    @property
    def mean(self) -> float:
        return self._sum / self._n if self._n else 0.0

    def update(self, value: float) -> bool:
        """Add a new observation. Returns True if drift detected."""
        self._n += 1
        self._sum += value
        mean = self._sum / self._n

        self._cumulative += value - mean - self.delta
        self._min_cumulative = min(self._min_cumulative, self._cumulative)

        self.drift_detected = (self._cumulative - self._min_cumulative) > self.threshold
        return self.drift_detected

    def reset(self) -> None:
        self._n = 0
        self._sum = 0.0
        self._cumulative = 0.0
        self._min_cumulative = float("inf")
        self.drift_detected = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "detector": "page_hinkley",
            "delta": self.delta,
            "threshold": self.threshold,
            "n": self._n,
            "mean": self.mean,
            "drift_detected": self.drift_detected,
        }


# ---------------------------------------------------------------------------
# CUSUM (Cumulative Sum Control Chart)
# ---------------------------------------------------------------------------

class CUSUMDetector:
    """CUSUM detector for detecting shifts in the mean (both directions).

    Maintains two cumulative sums — one for upward shift and one for
    downward shift — and signals drift when either exceeds the threshold.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 5.0) -> None:
        self.delta = delta
        self.threshold = threshold
        self._n: int = 0
        self._sum: float = 0.0
        self._s_pos: float = 0.0
        self._s_neg: float = 0.0
        self.drift_detected: bool = False
        self.direction: str = ""

    @property
    def mean(self) -> float:
        return self._sum / self._n if self._n else 0.0

    def update(self, value: float) -> bool:
        """Add a new observation. Returns True if drift detected."""
        self._n += 1
        self._sum += value
        mean = self._sum / self._n

        self._s_pos = max(0.0, self._s_pos + value - mean - self.delta)
        self._s_neg = max(0.0, self._s_neg - value + mean - self.delta)

        if self._s_pos > self.threshold:
            self.drift_detected = True
            self.direction = "upward"
        elif self._s_neg > self.threshold:
            self.drift_detected = True
            self.direction = "downward"
        else:
            self.drift_detected = False
            self.direction = ""

        return self.drift_detected

    def reset(self) -> None:
        self._n = 0
        self._sum = 0.0
        self._s_pos = 0.0
        self._s_neg = 0.0
        self.drift_detected = False
        self.direction = ""

    def state_dict(self) -> dict[str, Any]:
        return {
            "detector": "cusum",
            "delta": self.delta,
            "threshold": self.threshold,
            "n": self._n,
            "mean": self.mean,
            "s_pos": self._s_pos,
            "s_neg": self._s_neg,
            "drift_detected": self.drift_detected,
            "direction": self.direction,
        }
