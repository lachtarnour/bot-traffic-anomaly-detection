from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score


def precision_recall_at_k(y_true, scores, k: int) -> dict[str, float | int]:
    """Compute ranking precision and recall among top-k anomaly scores."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    if len(scores) == 0:
        return {"precision_at_k": float("nan"), "recall_at_k": float("nan"), "k": 0}
    k = max(1, min(int(k), len(scores)))
    top_idx = np.argsort(scores)[::-1][:k]
    selected = np.zeros_like(y_true)
    selected[top_idx] = 1
    return {
        "precision_at_k": float(precision_score(y_true, selected, zero_division=0)),
        "recall_at_k": float(recall_score(y_true, selected, zero_division=0)),
        "k": int(k),
    }


def evaluate_scores(y_true, scores, top_k_fraction: float = 0.01) -> dict[str, Any]:
    """Evaluate anomaly scores. Higher scores mean more anomalous."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    metrics: dict[str, Any] = {}

    if len(scores) == 0:
        return metrics

    if len(np.unique(y_true)) >= 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["average_precision"] = float(average_precision_score(y_true, scores))
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    k = max(1, int(round(len(scores) * top_k_fraction)))
    metrics.update(precision_recall_at_k(y_true, scores, k))

    threshold = np.quantile(scores, 1 - top_k_fraction)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    metrics["threshold"] = float(threshold)
    metrics["positive_rate"] = float(y_true.mean()) if len(y_true) else 0.0
    return metrics


def score_summary(scores) -> dict[str, float]:
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return {}
    return {
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p50": float(np.quantile(scores, 0.50)),
        "p90": float(np.quantile(scores, 0.90)),
        "p95": float(np.quantile(scores, 0.95)),
        "p99": float(np.quantile(scores, 0.99)),
    }


def make_score_frame(original_df: pd.DataFrame, model_scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return a compact score table with one score/rank pair per model."""
    out = pd.DataFrame(index=original_df.index)
    for name, scores in model_scores.items():
        out[f"score_{name}"] = np.asarray(scores, dtype=float)
        out[f"rank_{name}"] = out[f"score_{name}"].rank(method="first", ascending=False).astype(int)
    for id_col in ["_id", "id", "request_id", "session_id"]:
        if id_col in original_df.columns:
            out.insert(0, id_col, original_df[id_col].astype(str).values)
            break
    return out.reset_index(drop=True)
