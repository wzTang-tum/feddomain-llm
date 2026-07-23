"""Command-line entry point: `feddomain run-experiment --config <path>`."""

from __future__ import annotations

import argparse

from .config import load_config
from .server.orchestrator import run_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="feddomain")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run-experiment", help="Run one federated experiment from a YAML config")
    run_p.add_argument("--config", required=True, help="Path to an experiment YAML config")

    args = parser.parse_args(argv)

    if args.command == "run-experiment":
        cfg = load_config(args.config)
        result = run_experiment(cfg)
        print(f"done: {result['output_dir']}")
        print(f"final global perplexity: {result['final_perplexity']:.3f}")
        if result["privacy_history"]:
            last = result["privacy_history"][-1]
            print(
                f"privacy @ round {last['round']}: "
                f"MI ROC-AUC={last['membership_inference']['roc_auc']:.3f}, "
                f"mean canary exposure={last['exposure']['mean_exposure']:.3f}"
            )


if __name__ == "__main__":
    main()
