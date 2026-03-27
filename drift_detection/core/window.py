"""Sliding window and reference window management."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


class SlidingWindow:
    """Fixed-size sliding window over a numeric stream.

    When the window is full and a new element is added, the oldest element
    is evicted.
    """

    def __init__(self, max_size: int = 500) -> None:
        self.max_size = max_size
        self._buffer: deque[float] = deque(maxlen=max_size)

    def add(self, value: float) -> None:
        self._buffer.append(value)

    def add_batch(self, values: Sequence[float] | np.ndarray) -> None:
        for v in values:
            self._buffer.append(float(v))

    @property
    def values(self) -> np.ndarray:
        return np.array(self._buffer, dtype=np.float64)

    @property
    def is_full(self) -> bool:
        return len(self._buffer) >= self.max_size

    @property
    def size(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        self._buffer.clear()

    def mean(self) -> float:
        if not self._buffer:
            return 0.0
        return float(np.mean(self.values))

    def std(self) -> float:
        if len(self._buffer) < 2:
            return 0.0
        return float(np.std(self.values, ddof=1))

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"SlidingWindow(size={self.size}/{self.max_size})"


class ReferenceWindow:
    """Stores the reference (baseline) distribution for a feature.

    Can be set once from training data and then queried for drift
    comparisons against the current window.
    """

    def __init__(self, data: Sequence[float] | np.ndarray | None = None) -> None:
        self._data: np.ndarray | None = None
        if data is not None:
            self.set(data)

    def set(self, data: Sequence[float] | np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float64).copy()

    @property
    def values(self) -> np.ndarray:
        if self._data is None:
            return np.array([], dtype=np.float64)
        return self._data

    @property
    def is_set(self) -> bool:
        return self._data is not None and len(self._data) > 0

    @property
    def size(self) -> int:
        return len(self._data) if self._data is not None else 0

    def mean(self) -> float:
        if not self.is_set:
            return 0.0
        return float(np.mean(self._data))

    def std(self) -> float:
        if not self.is_set or len(self._data) < 2:
            return 0.0
        return float(np.std(self._data, ddof=1))

    def __repr__(self) -> str:
        return f"ReferenceWindow(size={self.size})"


@dataclass
class FeatureWindows:
    """Manages reference + current windows for a single feature."""

    name: str
    reference: ReferenceWindow = field(default_factory=ReferenceWindow)
    current: SlidingWindow = field(default_factory=lambda: SlidingWindow(500))

    def set_reference(self, data: Sequence[float] | np.ndarray) -> None:
        self.reference.set(data)

    def add_current(self, value: float) -> None:
        self.current.add(value)

    def add_current_batch(self, values: Sequence[float] | np.ndarray) -> None:
        self.current.add_batch(values)
