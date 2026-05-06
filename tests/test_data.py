from __future__ import annotations

import json

import pandas as pd

from bot_detection.data import load_json_dump, normalize_mongo_value, split_features_target


def test_normalize_mongo_extended_json():
    value = {
        "_id": {"$oid": "abc"},
        "created_at": {"$date": "2026-01-01T00:00:00Z"},
        "count": {"$numberLong": "12"},
    }
    out = normalize_mongo_value(value)
    assert out["_id"] == "abc"
    assert out["created_at"] == "2026-01-01T00:00:00Z"
    assert out["count"] == 12


def test_load_jsonl_and_flatten(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps({"_id": {"$oid": "1"}, "request": {"path": "/"}, "label": 0}) + "\n" +
        json.dumps({"_id": {"$oid": "2"}, "request": {"path": "/login"}, "label": 1}) + "\n",
        encoding="utf-8",
    )
    df = load_json_dump(path)
    assert df.shape[0] == 2
    assert "request.path" in df.columns
    assert df.loc[0, "_id"] == "1"


def test_split_features_target_infers_label():
    df = pd.DataFrame({"a": [1, 2], "label": [0, 1]})
    X, y, target = split_features_target(df)
    assert target == "label"
    assert list(X.columns) == ["a"]
    assert y is not None
    assert y.tolist() == [0, 1]
