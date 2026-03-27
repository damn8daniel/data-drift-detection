"""CLI interface built with Typer."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="drift-detect",
    help="Data Drift Detection Engine — CLI",
    add_completion=False,
)
console = Console()


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    config: str = typer.Option("config.yaml", help="Path to config file"),
) -> None:
    """Start the drift detection API server."""
    import os
    os.environ["DRIFT_CONFIG"] = config

    import uvicorn
    from drift_detection.api.server import create_app

    app_ = create_app()
    console.print(f"[bold green]Starting server on {host}:{port}[/]")
    uvicorn.run(app_, host=host, port=port)


@app.command()
def demo(
    steps: int = typer.Option(2000, help="Number of data points"),
) -> None:
    """Run a synthetic drift demo and print results."""
    import asyncio
    asyncio.run(_run_demo(steps))


async def _run_demo(steps: int) -> None:
    import numpy as np
    from drift_detection.config import load_config
    from drift_detection.core.drift_types import DriftAnalyzer, DriftType
    from drift_detection.core.detectors import ADWINDetector
    from drift_detection.core.window import SlidingWindow, ReferenceWindow

    console.print("[bold]Running synthetic drift demo...[/]\n")

    rng = np.random.default_rng(42)
    config = load_config()

    # Generate reference data
    ref_data = rng.normal(0, 1, 1000)
    ref = ReferenceWindow(ref_data)

    analyzer = DriftAnalyzer(
        psi_threshold=config.thresholds.psi,
        kl_threshold=config.thresholds.kl_divergence,
        ks_threshold=config.thresholds.ks_statistic,
    )

    adwin = ADWINDetector(delta=0.002)
    current = SlidingWindow(500)

    drift_events = []
    for i in range(steps):
        # Introduce drift at step 1000
        if i < 1000:
            val = rng.normal(0, 1)
        else:
            val = rng.normal(1.5, 1.5)  # Mean and variance shift

        current.add(val)
        detected = adwin.update(val)
        if detected:
            drift_events.append(i)

        if i > 0 and i % 500 == 0 and current.is_full:
            result = analyzer.analyze("feature_0", ref.values, current.values)

            table = Table(title=f"Step {i}")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")
            table.add_column("Drift?", style="bold")

            for k, v in result.metrics.items():
                vote = result.details.get("votes", {}).get(k.replace("_p_value", "").replace("_statistic", ""), False)
                flag = "[red]YES[/]" if vote else "[green]no[/]"
                table.add_row(k, f"{v:.6f}", flag)

            status = "[bold red]DRIFT DETECTED[/]" if result.is_drifted else "[bold green]No drift[/]"
            table.add_row("Overall", status, "")
            console.print(table)
            console.print()

    console.print(f"ADWIN detected {len(drift_events)} change points")
    if drift_events:
        console.print(f"First detection at step {drift_events[0]}")


@app.command()
def report(
    config: str = typer.Option("config.yaml", help="Path to config file"),
) -> None:
    """Generate a sample drift report."""
    import numpy as np
    from drift_detection.core.drift_types import DriftAnalyzer
    from drift_detection.visualization.report import generate_report

    console.print("[bold]Generating sample drift report...[/]")

    rng = np.random.default_rng(42)
    analyzer = DriftAnalyzer()

    features = {
        "age": (rng.normal(35, 10, 1000), rng.normal(38, 12, 500)),
        "income": (rng.lognormal(10, 1, 1000), rng.lognormal(10.5, 1.2, 500)),
        "score": (rng.uniform(0, 1, 1000), rng.uniform(0, 1, 500)),
    }

    results = {}
    ref_data = {}
    cur_data = {}
    for name, (ref, cur) in features.items():
        r = analyzer.analyze(name, ref, cur)
        results[name] = r.to_dict()
        ref_data[name] = ref
        cur_data[name] = cur

    path = generate_report(results, ref_data, cur_data)
    console.print(f"[bold green]Report saved to {path}[/]")


if __name__ == "__main__":
    app()
