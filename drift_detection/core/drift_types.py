"""Drift type definitions and multi-test analyser."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np

from drift_detection.core.statistics import (
    chi_square_test,
    jensen_shannon_divergence,
    kl_divergence,
    ks_test,
    population_stability_index,
    wasserstein_distance,
)
from drift_detection.core.window import FeatureWindows


class DriftType(str, Enum):
    DATA = "data_drift"
    CONCEPT = "concept_drift"
    PREDICTION = "prediction_drift"
    FEATURE = "feature_drift"


@dataclass
class DriftResult:
    """Result of a drift check for one feature."""

    feature: str
    drift_type: DriftType
    is_drifted: bool
    timestamp: float = field(default_factory=time.time)
    metrics: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "drift_type": self.drift_type.value,
            "is_drifted": self.is_drifted,
            "timestamp": self.timestamp,
            "metrics": self.metrics,
            "details": self.details,
        }


class DriftAnalyzer:
    """Runs all statistical tests and produces a DriftResult."""

    def __init__(
        self,
        psi_threshold: float = 0.2,
        kl_threshold: float = 0.1,
        ks_threshold: float = 0.05,
        chi2_threshold: float = 0.05,
        wasserstein_threshold: float = 0.1,
        js_threshold: float = 0.1,
        n_bins: int = 50,
    ) -> None:
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.ks_threshold = ks_threshold       # p-value threshold
        self.chi2_threshold = chi2_threshold   # p-value threshold
        self.wasserstein_threshold = wasserstein_threshold
        self.js_threshold = js_threshold
        self.n_bins = n_bins

    def analyze(
        self,
        feature_name: str,
        reference: np.ndarray,
        current: np.ndarray,
        drift_type: DriftType = DriftType.DATA,
    ) -> DriftResult:
        """Run all tests between reference and current data."""
        if len(reference) < 10 or len(current) < 10:
            return DriftResult(
                feature=feature_name,
                drift_type=drift_type,
                is_drifted=False,
                details={"reason": "insufficient data"},
            )

        psi = population_stability_index(reference, current, self.n_bins)
        kl = kl_divergence(reference, current, self.n_bins)
        ks_stat, ks_p = ks_test(reference, current)
        chi2_stat, chi2_p = chi_square_test(reference, current, self.n_bins)
        wd = wasserstein_distance(reference, current)
        jsd = jensen_shannon_divergence(reference, current, self.n_bins)

        metrics = {
            "psi": round(psi, 6),
            "kl_divergence": round(kl, 6),
            "ks_statistic": round(ks_stat, 6),
            "ks_p_value": round(ks_p, 6),
            "chi2_statistic": round(chi2_stat, 6),
            "chi2_p_value": round(chi2_p, 6),
            "wasserstein": round(wd, 6),
            "jensen_shannon": round(jsd, 6),
        }

        # A feature is considered drifted if any test flags it
        votes = {
            "psi": psi > self.psi_threshold,
            "kl_divergence": kl > self.kl_threshold,
            "ks_test": ks_p < self.ks_threshold,
            "chi_square": chi2_p < self.chi2_threshold,
            "wasserstein": wd > self.wasserstein_threshold,
            "jensen_shannon": jsd > self.js_threshold,
        }

        drift_count = sum(votes.values())
        is_drifted = drift_count >= 2  # At least 2 tests must agree

        return DriftResult(
            feature=feature_name,
            drift_type=drift_type,
            is_drifted=is_drifted,
            metrics=metrics,
            details={
                "votes": {k: bool(v) for k, v in votes.items()},
                "drift_count": drift_count,
                "total_tests": len(votes),
            },
        )

    def analyze_feature_windows(
        self,
        fw: FeatureWindows,
        drift_type: DriftType = DriftType.DATA,
    ) -> DriftResult:
        """Analyze drift for a FeatureWindows object."""
        return self.analyze(
            feature_name=fw.name,
            reference=fw.reference.values,
            current=fw.current.values,
            drift_type=drift_type,
        )
