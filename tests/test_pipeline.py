from __future__ import annotations

import json

from bot_detection.pipeline import run_pipeline


def test_pipeline_runs_end_to_end(tmp_path):
    input_path = tmp_path / "events.jsonl"
    rows = [
        {"_id": {"$oid": "1"}, "created_at": {"$date": "2026-01-01T10:00:00Z"}, "status": 200, "ua": "Mozilla", "label": 0},
        {"_id": {"$oid": "2"}, "created_at": {"$date": "2026-01-01T10:01:00Z"}, "status": 200, "ua": "Firefox", "label": 0},
        {"_id": {"$oid": "3"}, "created_at": {"$date": "2026-01-01T10:02:00Z"}, "status": 429, "ua": "Headless", "label": 1},
        {"_id": {"$oid": "4"}, "created_at": {"$date": "2026-01-01T10:03:00Z"}, "status": 403, "ua": "curl", "label": 1},
    ]
    input_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    config = {
        "random_state": 42,
        "preprocessing": {"hash_dim": 16, "exclude_columns": ["_id"]},
        "models": {
            "rrcf": {"enabled": False},
            "isolation_forest": {"enabled": True, "n_estimators": 20, "contamination": "auto", "random_state": 42},
            "local_outlier_factor": {"enabled": False},
        },
        "evaluation": {"top_k_fraction": 0.5, "positive_label_values": [1]},
    }
    output_path = tmp_path / "outputs" / "results.json"
    results = run_pipeline(input_path, config, output_path)
    assert output_path.exists()
    assert (tmp_path / "outputs" / "experiment_scores.csv").exists()
    assert "isolation_forest" in results["models"]
