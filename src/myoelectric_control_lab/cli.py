from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data.grabmyo import inspect_grabmyo_root
from .evaluation.experiments import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myo-lab",
        description="Offline EMG gesture-recognition benchmark runner.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-dataset")
    inspect_parser.add_argument("--data-root", required=True, type=Path)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True, type=Path)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "inspect-dataset":
        print(inspect_grabmyo_root(args.data_root))
        return
    if args.command == "run":
        result = run_experiment(load_config(args.config))
        print(f"Report written to: {result.report_path}")
        print(f"Artifacts written to: {result.run_dir}")
        return
    raise ValueError(f"Unknown command: {args.command}")

