"""Tests for online change-point detectors."""

import numpy as np
import pytest

from drift_detection.core.detectors import ADWINDetector, CUSUMDetector, PageHinkleyDetector


RNG = np.random.default_rng(123)


class TestADWIN:
    def test_no_drift_on_stationary(self):
        det = ADWINDetector(delta=0.002)
        data = RNG.normal(0, 1, 500)
        drifts = sum(det.update(v) for v in data)
        assert drifts == 0, f"ADWIN should not flag stationary data, got {drifts} drifts"

    def test_detects_mean_shift(self):
        det = ADWINDetector(delta=0.002)
        data = np.concatenate([RNG.normal(0, 1, 300), RNG.normal(5, 1, 300)])
        drifts = sum(det.update(v) for v in data)
        assert drifts > 0, "ADWIN should detect mean shift"

    def test_state_dict(self):
        det = ADWINDetector()
        det.update(1.0)
        s = det.state_dict()
        assert s["detector"] == "adwin"
        assert "mean" in s

    def test_reset(self):
        det = ADWINDetector()
        for v in RNG.normal(0, 1, 100):
            det.update(v)
        det.reset()
        assert det._width == 0


class TestPageHinkley:
    def test_no_drift_on_stationary(self):
        det = PageHinkleyDetector(delta=0.005, threshold=50.0)
        data = RNG.normal(0, 0.1, 500)
        drifts = sum(det.update(v) for v in data)
        assert drifts == 0

    def test_detects_mean_shift(self):
        det = PageHinkleyDetector(delta=0.005, threshold=10.0)
        data = np.concatenate([RNG.normal(0, 0.1, 200), RNG.normal(3, 0.1, 200)])
        drifts = sum(det.update(v) for v in data)
        assert drifts > 0

    def test_reset(self):
        det = PageHinkleyDetector()
        det.update(1.0)
        det.reset()
        assert det._n == 0


class TestCUSUM:
    def test_no_drift_on_stationary(self):
        det = CUSUMDetector(delta=0.005, threshold=50.0)
        data = RNG.normal(0, 0.1, 500)
        drifts = sum(det.update(v) for v in data)
        assert drifts == 0

    def test_detects_upward_shift(self):
        det = CUSUMDetector(delta=0.005, threshold=5.0)
        data = np.concatenate([RNG.normal(0, 0.1, 200), RNG.normal(3, 0.1, 200)])
        any_drift = any(det.update(v) for v in data)
        assert any_drift

    def test_detects_downward_shift(self):
        det = CUSUMDetector(delta=0.005, threshold=5.0)
        data = np.concatenate([RNG.normal(5, 0.1, 200), RNG.normal(0, 0.1, 200)])
        any_drift = any(det.update(v) for v in data)
        assert any_drift

    def test_state_dict_has_direction(self):
        det = CUSUMDetector(delta=0.005, threshold=5.0)
        for v in np.concatenate([RNG.normal(0, 0.1, 200), RNG.normal(5, 0.1, 200)]):
            det.update(v)
        s = det.state_dict()
        assert "direction" in s
