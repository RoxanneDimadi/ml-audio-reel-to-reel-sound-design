"""Command-line entry point: ``uv run tapefool <stage> [--config PATH]``."""

from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.logging import RichHandler

from tapefool.config import ConfigError, load_config, load_env
from tapefool.stages import (
    PIPELINE_ORDER,
    STAGE_BY_NAME,
    STAGES,
    StageInputError,
    StageNotImplementedError,
)

console = Console()
log = logging.getLogger("tapefool")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tapefool", description="Can studio effects fool a tape detector?"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    sub = parser.add_subparsers(dest="stage", required=True, metavar="STAGE")
    for stage in STAGES:
        p = sub.add_parser(stage.name, help=f"[{stage.phase}] {stage.help}")
        p.add_argument("--config", default=None, help="Config YAML (default: $TAPEFOOL_CONFIG)")
    p = sub.add_parser("all", help="Run every stage in order")
    p.add_argument("--config", default=None, help="Config YAML (default: $TAPEFOOL_CONFIG)")
    sub.add_parser("list", help="List stages with their phase")
    return parser


def run_stage(name: str, config_path: str | None) -> None:
    stage = STAGE_BY_NAME[name]
    cfg = load_config(config_path)
    console.rule(f"[bold]{stage.name}[/] · {stage.phase} · config {cfg.source} ({cfg.hash})")
    stage.check_inputs(cfg)
    stage.load()(cfg)


def tolerate_unencodable_output() -> None:
    """Replace characters the console cannot encode instead of crashing.

    On Windows, output redirected to a file or pipe (``> stage.log``, ``| tee``) uses cp1252,
    which has no ``≥``; a stage that prints its report would fail after doing its work.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    tolerate_unencodable_output()
    load_env()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    try:
        if args.stage == "list":
            for s in STAGES:
                console.print(f"[cyan]{s.name:<18}[/] {s.phase:<24} {s.help}")
            return 0
        names = PIPELINE_ORDER if args.stage == "all" else [args.stage]
        for name in names:
            run_stage(name, args.config)
    except (ConfigError, StageInputError) as exc:
        console.print(f"[red]Error:[/] {exc}")
        return 2
    except StageNotImplementedError as exc:
        console.print(f"[yellow]Not yet built:[/] {exc}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
