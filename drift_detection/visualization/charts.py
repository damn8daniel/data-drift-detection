"""Plotly chart generators for drift visualisation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def distribution_comparison(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "feature",
    n_bins: int = 50,
) -> go.Figure:
    """Overlaid histograms of reference vs. current distribution."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=reference, name="Reference", opacity=0.6,
        nbinsx=n_bins, marker_color="#636EFA",
    ))
    fig.add_trace(go.Histogram(
        x=current, name="Current", opacity=0.6,
        nbinsx=n_bins, marker_color="#EF553B",
    ))
    fig.update_layout(
        title=f"Distribution Comparison — {feature_name}",
        barmode="overlay",
        xaxis_title="Value",
        yaxis_title="Count",
        template="plotly_white",
    )
    return fig


def drift_metrics_timeline(
    timestamps: Sequence[float],
    metrics: dict[str, Sequence[float]],
    feature_name: str = "feature",
) -> go.Figure:
    """Time series of drift metrics."""
    fig = go.Figure()
    for name, values in metrics.items():
        fig.add_trace(go.Scatter(
            x=list(timestamps),
            y=list(values),
            mode="lines+markers",
            name=name,
        ))
    fig.update_layout(
        title=f"Drift Metrics Over Time — {feature_name}",
        xaxis_title="Step",
        yaxis_title="Metric Value",
        template="plotly_white",
    )
    return fig


def ecdf_comparison(
    reference: np.ndarray,
    current: np.ndarray,
    feature_name: str = "feature",
) -> go.Figure:
    """Empirical CDF comparison between reference and current."""
    ref_sorted = np.sort(reference)
    cur_sorted = np.sort(current)
    ref_cdf = np.arange(1, len(ref_sorted) + 1) / len(ref_sorted)
    cur_cdf = np.arange(1, len(cur_sorted) + 1) / len(cur_sorted)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ref_sorted, y=ref_cdf, mode="lines", name="Reference ECDF"))
    fig.add_trace(go.Scatter(x=cur_sorted, y=cur_cdf, mode="lines", name="Current ECDF"))
    fig.update_layout(
        title=f"ECDF Comparison — {feature_name}",
        xaxis_title="Value",
        yaxis_title="Cumulative Probability",
        template="plotly_white",
    )
    return fig


def feature_drift_heatmap(
    feature_names: list[str],
    metric_names: list[str],
    values: np.ndarray,
) -> go.Figure:
    """Heatmap of drift metrics across features."""
    fig = go.Figure(data=go.Heatmap(
        z=values,
        x=metric_names,
        y=feature_names,
        colorscale="RdYlGn_r",
        text=np.round(values, 4),
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title="Feature Drift Heatmap",
        template="plotly_white",
    )
    return fig


def detector_state_chart(
    steps: Sequence[int],
    values: Sequence[float],
    drift_points: Sequence[int],
    detector_name: str = "ADWIN",
) -> go.Figure:
    """Show stream values with drift detection points marked."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(steps), y=list(values),
        mode="lines", name="Stream",
        line=dict(color="#636EFA"),
    ))
    if drift_points:
        drift_vals = [values[i] for i in drift_points if i < len(values)]
        fig.add_trace(go.Scatter(
            x=list(drift_points), y=drift_vals,
            mode="markers", name="Drift Detected",
            marker=dict(color="red", size=10, symbol="x"),
        ))
    fig.update_layout(
        title=f"{detector_name} — Change Detection",
        xaxis_title="Step",
        yaxis_title="Value",
        template="plotly_white",
    )
    return fig
