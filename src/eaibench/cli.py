"""CLI entry point for eaibench."""

import json
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from eaibench.benchmark import BenchmarkRunner
from eaibench.hardware import detect_hardware
from eaibench.models import BenchmarkConfig, TaskType

app = typer.Typer(
    name="eaibench",
    help="Benchmark edge AI models against cloud APIs.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def compare(
    models: str = typer.Argument(help="Comma-separated model names"),
    task: str = typer.Option("summarization", "--task", "-t", help="Benchmark task"),
    samples: int = typer.Option(5, "--samples", "-n", help="Number of samples per task"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file (json/md)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Compare models on a benchmark task."""
    model_list = [m.strip() for m in models.split(",")]
    try:
        task_type = TaskType(task)
    except ValueError:
        console.print(f"[red]Unknown task: {task}. Choose from: {[t.value for t in TaskType]}[/red]")
        raise typer.Exit(1)

    config = BenchmarkConfig(models=model_list, task=task_type, samples=samples)
    runner = BenchmarkRunner(config)

    with console.status("[bold green]Running benchmarks..."):
        results = runner.run()

    # Display results table
    table = Table(title=f"Benchmark: {task}")
    table.add_column("Model", style="cyan")
    table.add_column("Avg Latency (s)", justify="right")
    table.add_column("Quality Score", justify="right")
    table.add_column("Cost (per 1K)", justify="right")
    table.add_column("Overall", justify="right", style="bold")

    for r in results:
        table.add_row(
            r.model,
            f"{r.avg_latency:.2f}",
            f"{r.quality_score:.3f}",
            f"${r.cost_per_1k:.4f}",
            f"{r.overall_score:.3f}",
        )

    console.print(table)

    if output:
        path = Path(output)
        data = [r.model_dump() for r in results]
        if path.suffix == ".json":
            path.write_text(json.dumps(data, indent=2, default=str))
        else:
            md = _results_to_markdown(results, task)
            path.write_text(md)
        console.print(f"[green]Results saved to {output}[/green]")


@app.command()
def hardware():
    """Detect and display hardware capabilities."""
    hw = detect_hardware()
    console.print(hw.to_rich())


@app.command()
def tasks():
    """List available benchmark tasks."""
    for t in TaskType:
        console.print(f"  [cyan]{t.value}[/cyan]")


@app.command()
def models():
    """List supported models."""
    from eaibench.registry import MODEL_REGISTRY

    table = Table(title="Supported Models")
    table.add_column("Name", style="cyan")
    table.add_column("Provider")
    table.add_column("Type")
    table.add_column("Cost/1K tokens")

    for name, info in MODEL_REGISTRY.items():
        table.add_row(name, info["provider"], info["type"], f"${info['cost_per_1k_tokens']:.4f}")

    console.print(table)


def _results_to_markdown(results, task: str) -> str:
    lines = [f"# Benchmark Results: {task}\n"]
    lines.append("| Model | Latency (s) | Quality | Cost/1K | Overall |")
    lines.append("|-------|------------|---------|---------|---------|")
    for r in results:
        lines.append(
            f"| {r.model} | {r.avg_latency:.2f} | {r.quality_score:.3f} | ${r.cost_per_1k:.4f} | {r.overall_score:.3f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    app()
