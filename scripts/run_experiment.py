from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bot_detection.pipeline import run_pipeline
from bot_detection.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bot-traffic anomaly detection experiment.")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"), help="Path to YAML config.")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSON or JSONL dataset.")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment_results.json"), help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_pipeline(input_path=args.input, config=config, output_path=args.output)


if __name__ == "__main__":
    main()
