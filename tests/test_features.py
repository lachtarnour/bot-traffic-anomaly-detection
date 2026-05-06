from __future__ import annotations

import pandas as pd

from bot_detection.features import FeaturePreprocessor


def test_feature_preprocessor_smoke_with_nested_like_values():
    df = pd.DataFrame(
        {
            "status": [200, 200, 429],
            "latency_ms": [120.0, 160.0, None],
            "user_agent": ["Mozilla", "Firefox", {"raw": "Headless"}],
            "has_cookie": ["true", "false", None],
            "created_at": ["2026-01-01T10:00:00Z", "2026-01-01T11:00:00Z", "2026-01-02T11:00:00Z"],
        }
    )
    prep = FeaturePreprocessor(hash_dim=16)
    X = prep.fit_transform(df)
    assert X.shape[0] == 3
    assert X.shape[1] > 0
    assert "created_at" in prep.metadata.datetime_columns


def test_feature_preprocessor_transform_keeps_dimension():
    train = pd.DataFrame({"n": [1, 2], "cat": ["a", "b"]})
    test = pd.DataFrame({"n": [3], "cat": ["new"]})
    prep = FeaturePreprocessor(hash_dim=8)
    X_train = prep.fit_transform(train)
    X_test = prep.transform(test)
    assert X_test.shape[1] == X_train.shape[1]
