# Data Drift Detection Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Real-time monitoring system for detecting data drift in ML models running in production. Implements statistical tests **from scratch**, provides online change-point detectors, a REST + WebSocket API, a live dashboard, and automated retrain signals.

## Architecture

```mermaid
graph TB
    subgraph Data Sources
        A[ML Pipeline] -->|feature values| B[REST API]
        A2[Batch Job] -->|bulk ingest| B
    end

    subgraph Drift Detection Engine
        B --> C[Stream Processor]
        C --> D[Sliding Window Manager]
        D --> E[Statistical Tests]
        D --> F[Online Detectors]
        E --> G{Drift Decision}
        F --> G
        G -->|drift detected| H[Alert Manager]
        G -->|drift detected| I[Retrain Trigger]
        G --> J[SQLite Storage]
    end

    subgraph Outputs
        H --> K[Webhooks / Notifications]
        I --> L[Retrain Signal]
        J --> M[Dashboard]
        J --> N[HTML Reports]
        C -->|WebSocket| M
    end
```

## Features

### Statistical Tests (implemented from scratch)
| Test | What it measures | Drift threshold |
|------|-----------------|-----------------|
| **PSI** (Population Stability Index) | Distribution shift magnitude | > 0.2 |
| **KL Divergence** | Information loss between distributions | > 0.1 |
| **KS Test** | Max ECDF distance + p-value | p < 0.05 |
| **Chi-Square** | Categorical/binned distribution fit | p < 0.05 |
| **Wasserstein Distance** | Earth Mover's Distance | > 0.1 |
| **Jensen-Shannon Divergence** | Symmetric KL variant | > 0.1 |

### Online Change-Point Detectors
- **ADWIN** — adaptive windowing with Hoeffding bound
- **Page-Hinkley** — cumulative deviation tracker
- **CUSUM** — bilateral cumulative sum control chart

### Drift Types
- **Data drift** — input feature distributions change
- **Concept drift** — relationship between features and target changes
- **Prediction drift** — model output distribution shifts
- **Feature drift** — individual feature monitoring

### Infrastructure
- Real-time web dashboard with WebSocket updates
- REST API for ingestion, status, alerts, history
- SQLite persistence for metrics history
- Configurable webhook alerting with cooldowns
- Auto-retrain signal when sustained drift is detected
- HTML report generation with interactive Plotly charts
- CLI for server, demo, and report generation

## Quick Start

```bash
# Clone and install
git clone <repo-url> && cd data-drift-detection
pip install -e ".[dev]"

# Run the synthetic drift demo
python -m drift_detection demo

# Generate a sample report
python -m drift_detection report

# Start the API server + dashboard
python -m drift_detection serve
# Open http://localhost:8000
```

## Usage

### Python API

```python
import numpy as np
from drift_detection.core import (
    population_stability_index,
    ks_test,
    DriftAnalyzer,
    ADWINDetector,
)

# Statistical tests
reference = np.random.normal(0, 1, 1000)
current = np.random.normal(0.5, 1.2, 1000)

psi = population_stability_index(reference, current)
ks_stat, ks_p = ks_test(reference, current)

# Full analysis
analyzer = DriftAnalyzer(psi_threshold=0.2)
result = analyzer.analyze("my_feature", reference, current)
print(result.is_drifted, result.metrics)

# Online detection
detector = ADWINDetector(delta=0.002)
for value in data_stream:
    if detector.update(value):
        print("Change point detected!")
```

### REST API

```bash
# Register a feature with reference data
curl -X POST http://localhost:8000/api/v1/features/register \
  -H "Content-Type: application/json" \
  -d '{"name": "age", "reference_data": [25, 30, 35, ...]}'

# Ingest a single observation
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"values": {"age": 42, "income": 55000}}'

# Batch ingest
curl -X POST http://localhost:8000/api/v1/ingest/batch \
  -H "Content-Type: application/json" \
  -d '{"values": {"age": [42, 38, 55], "income": [55000, 62000, 48000]}}'

# Check status
curl http://localhost:8000/api/v1/status

# View alerts
curl http://localhost:8000/api/v1/alerts

# Drift history
curl http://localhost:8000/api/v1/history?feature=age&limit=50
```

### WebSocket

```javascript
const ws = new WebSocket("ws://localhost:8000/ws/drift");
ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === "drift_event") {
        console.log("Drift detected:", data.data);
    }
};
```

## Examples

```bash
# Full synthetic drift simulation with alerting + report
python examples/synthetic_drift.py

# Scikit-learn model with feature + prediction drift
python examples/sklearn_integration.py
```

## Configuration

All settings are in `config.yaml`:

```yaml
windows:
  reference_size: 1000
  current_size: 500
  slide_step: 100

thresholds:
  psi: 0.2
  kl_divergence: 0.1
  ks_statistic: 0.05

detectors:
  adwin:
    delta: 0.002
  cusum:
    threshold: 5.0

alerting:
  enabled: true
  cooldown_seconds: 300
  webhooks:
    - url: "https://hooks.slack.com/services/..."
```

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
data-drift-detection/
├── drift_detection/
│   ├── core/
│   │   ├── statistics.py      # PSI, KL, KS, Chi2, Wasserstein, JSD — from scratch
│   │   ├── detectors.py       # ADWIN, Page-Hinkley, CUSUM
│   │   ├── window.py          # Sliding + reference window management
│   │   └── drift_types.py     # Drift types, multi-test analyzer
│   ├── monitor/
│   │   ├── stream.py          # Async stream processor
│   │   ├── alerting.py        # Alert rules, webhooks, cooldowns
│   │   └── retrain.py         # Auto-retrain signal generator
│   ├── api/
│   │   ├── server.py          # FastAPI app with lifespan
│   │   ├── routes.py          # REST endpoints
│   │   └── websocket.py       # Real-time WebSocket updates
│   ├── storage/
│   │   └── database.py        # Async SQLite backend
│   ├── visualization/
│   │   ├── charts.py          # Plotly chart generators
│   │   └── report.py          # HTML report with embedded charts
│   ├── cli.py                 # Typer CLI (serve, demo, report)
│   └── config.py              # YAML config loader
├── dashboard/
│   └── index.html             # Real-time web dashboard
├── tests/
│   ├── test_statistics.py     # Validates against SciPy
│   ├── test_detectors.py      # Online detector tests
│   └── test_api.py            # API integration tests
├── examples/
│   ├── synthetic_drift.py     # Full simulation demo
│   └── sklearn_integration.py # ML model integration
├── config.yaml
├── pyproject.toml
└── requirements.txt
```

## License

MIT
