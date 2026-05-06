from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a compact anomaly-ranking CSV from experiment scores.")
    parser.add_argument("--input", type=Path, default=Path("outputs/experiment_scores.csv"), help="Score CSV path.")
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"), help="Output CSV path.")
    parser.add_argument("--score-column", type=str, default=None, help="Score column to use. Defaults to first score_* column.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    score_cols = [c for c in df.columns if c.startswith("score_")]
    if not score_cols:
        raise ValueError("No score_* column found in input file.")
    score_col = args.score_column or score_cols[0]
    if score_col not in df.columns:
        raise ValueError(f"Score column not found: {score_col}")

    id_candidates = ["_id", "id", "request_id", "session_id"]
    id_col = next((col for col in id_candidates if col in df.columns), None)
    out = pd.DataFrame()
    out[id_col or "row_id"] = df[id_col] if id_col else range(len(df))
    out["anomaly_score"] = df[score_col]
    out["anomaly_rank"] = out["anomaly_score"].rank(method="first", ascending=False).astype(int)
    out = out.sort_values("anomaly_rank")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Saved submission to {args.output}")


if __name__ == "__main__":
    main()
