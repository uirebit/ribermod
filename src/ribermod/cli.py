"""Command line interface for ribermod."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click
import structlog

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.orchestrator import PipelineOrchestrator


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, stream=sys.stderr, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """ribermod: modular OCR + NLP pipeline for unstructured documentation."""
    ctx.ensure_object(dict)
    _setup_logging(verbose)


@main.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to a pipeline YAML configuration.",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to a document (image or PDF).",
)
@click.option(
    "--intermediate-dir",
    type=click.Path(path_type=Path),
    default=Path("data/intermediate"),
    show_default=True,
    help="Directory where intermediate JSONs are written.",
)
@click.option(
    "--run-id",
    type=str,
    default=None,
    help="Run identifier; a random 12-char hex is generated if omitted.",
)
def run(
    config: Path,
    input_path: Path,
    intermediate_dir: Path,
    run_id: str | None,
) -> None:
    """Run the pipeline on a single document."""
    pipeline_config = PipelineConfig.from_yaml(config)
    orchestrator = PipelineOrchestrator(
        config=pipeline_config,
        intermediate_dir=intermediate_dir,
        run_id=run_id,
    )
    result = orchestrator.run(input_path)

    # Final result to stdout as JSON (intermediates already on disk)
    click.echo(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))


@main.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--split",
    type=click.Choice(["train", "test"]),
    default="test",
    show_default=True,
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=Path("data/sroie"),
    show_default=True,
)
def evaluate(config: Path, split: str, data_root: Path) -> None:
    """Run the pipeline over a full SROIE split and report per-field metrics.

    This is a scaffold. The full evaluation logic (CER/WER on OCR text,
    precision/recall/F1 on extracted fields) is implemented in
    ``scripts/run_ablation_study.py`` and will be consolidated here once
    the ablation study is in place.
    """
    click.echo(
        f"[WIP] evaluate: config={config} split={split} data_root={data_root}\n"
        "See scripts/run_ablation_study.py for the current evaluation entry point.",
        err=True,
    )


if __name__ == "__main__":
    main()
