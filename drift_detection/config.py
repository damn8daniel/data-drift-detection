"""Configuration management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class WindowConfig:
    reference_size: int = 1000
    current_size: int = 500
    slide_step: int = 100


@dataclass
class ThresholdConfig:
    psi: float = 0.2
    kl_divergence: float = 0.1
    ks_statistic: float = 0.05
    chi_square_p_value: float = 0.05
    wasserstein: float = 0.1
    jensen_shannon: float = 0.1


@dataclass
class ADWINConfig:
    delta: float = 0.002


@dataclass
class PageHinkleyConfig:
    delta: float = 0.005
    threshold: float = 50.0


@dataclass
class CUSUMConfig:
    delta: float = 0.005
    threshold: float = 5.0


@dataclass
class DetectorConfig:
    adwin: ADWINConfig = field(default_factory=ADWINConfig)
    page_hinkley: PageHinkleyConfig = field(default_factory=PageHinkleyConfig)
    cusum: CUSUMConfig = field(default_factory=CUSUMConfig)


@dataclass
class AlertingConfig:
    enabled: bool = True
    cooldown_seconds: int = 300
    webhooks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RetrainConfig:
    enabled: bool = True
    drift_count_threshold: int = 3
    window_seconds: int = 600


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class DatabaseConfig:
    path: str = "drift_metrics.db"


@dataclass
class ReportConfig:
    output_dir: str = "reports"
    auto_generate: bool = True
    interval_seconds: int = 3600


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    detectors: DetectorConfig = field(default_factory=DetectorConfig)
    alerting: AlertingConfig = field(default_factory=AlertingConfig)
    retrain: RetrainConfig = field(default_factory=RetrainConfig)
    report: ReportConfig = field(default_factory=ReportConfig)


def _apply_dict(obj: Any, data: dict) -> None:
    """Recursively apply dictionary values to a dataclass."""
    for key, value in data.items():
        if hasattr(obj, key):
            attr = getattr(obj, key)
            if isinstance(value, dict) and hasattr(attr, "__dataclass_fields__"):
                _apply_dict(attr, value)
            else:
                setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from YAML file, falling back to defaults."""
    cfg = Config()
    if path is None:
        path = os.environ.get("DRIFT_CONFIG", "config.yaml")
    p = Path(path)
    if p.exists():
        with open(p) as f:
            raw = yaml.safe_load(f) or {}
        _apply_dict(cfg, raw)
    return cfg
