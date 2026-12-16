"""Command line entry point: ``dfi <step> [--config ...] [--sample]``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import pipeline
from .config import load_config, make_context

STEPS = {
    "download": pipeline.step_download,
    "prepare": pipeline.step_prepare,
    "backtest": pipeline.step_backtest,
    "simulate": pipeline.step_simulate,
    "report": pipeline.step_report,
    "run": pipeline.run_all,
}

HELP = {
    "download": "fetch the dataset and cache it (or generate the synthetic sample)",
    "prepare": "clean, build the weekly SKU panel, select and classify SKUs",
    "backtest": "rolling-origin backtest of all models and the per-class selector",
    "simulate": "order-up-to inventory simulation for each method and service level",
    "report": "write summary.md, metrics.json and charts",
    "run": "all of the above",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dfi", description="Weekly SKU demand forecasting and inventory simulation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in STEPS:
        p = sub.add_parser(name, help=HELP[name])
        p.add_argument("--config", default="configs/default.yaml", help="path to the YAML config")
        p.add_argument("--sample", action="store_true", help="use the offline synthetic sample")
        p.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    ctx = make_context(load_config(args.config), sample=args.sample)
    STEPS[args.command](ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
