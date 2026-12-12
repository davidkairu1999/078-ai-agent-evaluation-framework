"""Reproducible independent agent evaluation and JSON/CSV export."""

import argparse
import json
import sys
from pathlib import Path

from .demo import run_demo, summary
from .evaluation import csv_report, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agenteval")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--split", choices=("development", "evaluation"), default="evaluation")
    evaluation.add_argument("--json", type=Path)
    evaluation.add_argument("--csv", type=Path)
    commands.add_parser("demo")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = run_demo()
        else:
            full = evaluate(args.split)
            if args.json:
                args.json.write_text(json.dumps(full, indent=2) + "\n")
            if args.csv:
                args.csv.write_text(csv_report(full))
            result = summary(full)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)[:300]}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
