"""Integration example — train a scikit-learn model, then detect data + prediction drift.

Run:
    pip install scikit-learn
    python examples/sklearn_integration.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drift_detection.config import load_config
from drift_detection.core.drift_types import DriftAnalyzer, DriftType
from drift_detection.monitor.stream import StreamProcessor
from drift_detection.visualization.report import generate_report


def make_dataset(rng: np.random.Generator, n: int, shift: float = 0.0):
    """Generate a simple classification dataset with optional covariate shift."""
    X = np.column_stack([
        rng.normal(0 + shift, 1, n),
        rng.normal(1 + shift * 0.5, 2, n),
        rng.exponential(1 + abs(shift) * 0.3, n),
    ])
    # Simple linear boundary + noise
    logits = X[:, 0] * 0.5 + X[:, 1] * (-0.3) + X[:, 2] * 0.2
    y = (logits + rng.normal(0, 0.3, n) > 0).astype(int)
    return X, y


async def main() -> None:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
    except ImportError:
        print("scikit-learn is required: pip install scikit-learn")
        return

    rng = np.random.default_rng(42)
    config = load_config()

    print("=" * 60)
    print("  SKLEARN INTEGRATION — Drift Detection Demo")
    print("=" * 60)

    # ---- Train model ----
    X_train, y_train = make_dataset(rng, 2000, shift=0.0)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    print(f"\nTraining accuracy: {train_acc:.3f}")

    feature_names = ["feature_0", "feature_1", "feature_2"]

    # ---- Setup processor ----
    processor = StreamProcessor(config)
    for i, name in enumerate(feature_names):
        processor.register_feature(name, X_train[:, i])

    # Also track predictions
    train_preds = model.predict_proba(X_train)[:, 1]
    processor.register_feature("prediction_prob", train_preds)

    analyzer = DriftAnalyzer(
        psi_threshold=config.thresholds.psi,
        kl_threshold=config.thresholds.kl_divergence,
        ks_threshold=config.thresholds.ks_statistic,
    )

    # ---- Simulate production with gradual drift ----
    print("\nSimulating production batches with increasing drift...\n")

    shifts = [0.0, 0.5, 1.0, 2.0, 3.0]

    for shift in shifts:
        X_prod, y_prod = make_dataset(rng, 500, shift=shift)
        preds = model.predict(X_prod)
        pred_probs = model.predict_proba(X_prod)[:, 1]
        acc = accuracy_score(y_prod, preds)

        print(f"--- Shift={shift:.1f} | Accuracy={acc:.3f} ---")

        # Analyze each feature
        for i, name in enumerate(feature_names):
            result = analyzer.analyze(name, X_train[:, i], X_prod[:, i], DriftType.FEATURE)
            flag = "DRIFT" if result.is_drifted else "ok"
            print(f"  {name:<12s} | {flag:<5s} | PSI={result.metrics['psi']:.4f}  WD={result.metrics['wasserstein']:.4f}")

        # Prediction drift
        result = analyzer.analyze("prediction_prob", train_preds, pred_probs, DriftType.PREDICTION)
        flag = "DRIFT" if result.is_drifted else "ok"
        print(f"  {'pred_prob':<12s} | {flag:<5s} | PSI={result.metrics['psi']:.4f}  WD={result.metrics['wasserstein']:.4f}")

        # Concept drift (accuracy degradation as proxy)
        if acc < train_acc - 0.1:
            print(f"  [CONCEPT DRIFT] Accuracy dropped from {train_acc:.3f} to {acc:.3f}")

        print()

    # ---- Generate Report for worst case ----
    X_prod, _ = make_dataset(rng, 500, shift=3.0)
    pred_probs = model.predict_proba(X_prod)[:, 1]

    results_dict = {}
    ref_data = {}
    cur_data = {}
    for i, name in enumerate(feature_names):
        r = analyzer.analyze(name, X_train[:, i], X_prod[:, i])
        results_dict[name] = r.to_dict()
        ref_data[name] = X_train[:, i]
        cur_data[name] = X_prod[:, i]

    r = analyzer.analyze("prediction_prob", train_preds, pred_probs)
    results_dict["prediction_prob"] = r.to_dict()
    ref_data["prediction_prob"] = train_preds
    cur_data["prediction_prob"] = pred_probs

    path = generate_report(results_dict, ref_data, cur_data, output_dir="reports")
    print(f"Report: {path}")
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
