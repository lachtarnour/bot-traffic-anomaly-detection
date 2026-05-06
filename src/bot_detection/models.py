from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


@dataclass
class ModelResult:
    name: str
    scores: np.ndarray
    metadata: dict[str, Any]


class RRCFAnomalyDetector:
    """Small wrapper around the optional `rrcf` package.

    Scores are averaged CoDisp values across trees. Higher scores mean more
    anomalous. RRCF requires dense vectors, so this wrapper refuses extremely
    wide matrices by default to avoid accidental memory blow-ups.
    """

    def __init__(
        self,
        n_trees: int = 50,
        tree_size: int = 256,
        random_state: int = 42,
        max_dense_features: int = 2048,
    ) -> None:
        self.n_trees = int(n_trees)
        self.tree_size = int(tree_size)
        self.random_state = int(random_state)
        self.max_dense_features = int(max_dense_features)
        self.available = True
        try:
            import rrcf  # type: ignore

            self.rrcf = rrcf
        except Exception:
            self.available = False
            self.rrcf = None

    def fit_score(self, X) -> np.ndarray:
        if not self.available:
            raise ImportError("Optional dependency `rrcf` is not installed.")
        X_dense = _to_dense_if_reasonable(X, max_features=self.max_dense_features)
        n_samples = X_dense.shape[0]
        if n_samples == 0:
            return np.array([], dtype=float)

        rng = np.random.default_rng(self.random_state)
        tree_size = min(self.tree_size, n_samples)
        points = np.arange(n_samples)
        forest = []

        for _ in range(self.n_trees):
            sample_indices = rng.choice(points, size=tree_size, replace=False)
            tree = self.rrcf.RCTree()
            for idx in sample_indices:
                tree.insert_point(X_dense[idx], index=int(idx))
            forest.append(tree)

        scores = np.zeros(n_samples, dtype=float)
        counts = np.zeros(n_samples, dtype=float)
        for tree in forest:
            for leaf_idx in tree.leaves:
                scores[int(leaf_idx)] += float(tree.codisp(leaf_idx))
                counts[int(leaf_idx)] += 1.0

        counts[counts == 0] = 1.0
        return scores / counts


def fit_rrcf(
    X,
    n_trees: int = 50,
    tree_size: int = 256,
    random_state: int = 42,
    max_dense_features: int = 2048,
) -> ModelResult:
    detector = RRCFAnomalyDetector(
        n_trees=n_trees,
        tree_size=tree_size,
        random_state=random_state,
        max_dense_features=max_dense_features,
    )
    scores = detector.fit_score(X)
    return ModelResult(
        name="rrcf",
        scores=np.asarray(scores, dtype=float),
        metadata={
            "n_trees": n_trees,
            "tree_size": tree_size,
            "available": detector.available,
            "max_dense_features": max_dense_features,
        },
    )


def fit_isolation_forest(
    X,
    n_estimators: int = 300,
    contamination: str | float = "auto",
    random_state: int = 42,
) -> ModelResult:
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X)
    scores = -model.score_samples(X)
    return ModelResult(
        name="isolation_forest",
        scores=np.asarray(scores, dtype=float),
        metadata={"n_estimators": n_estimators, "contamination": contamination},
    )


def fit_local_outlier_factor(
    X,
    n_neighbors: int = 35,
    contamination: str | float = "auto",
) -> ModelResult:
    n_neighbors = min(max(2, n_neighbors), max(2, X.shape[0] - 1))
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=False,
        n_jobs=-1,
    )
    labels = model.fit_predict(X)
    scores = -model.negative_outlier_factor_
    return ModelResult(
        name="local_outlier_factor",
        scores=np.asarray(scores, dtype=float),
        metadata={
            "n_neighbors": n_neighbors,
            "contamination": contamination,
            "outlier_count": int((labels == -1).sum()),
        },
    )


def _to_dense_if_reasonable(X, max_features: int):
    if X.shape[1] > max_features:
        raise ValueError(
            f"RRCF requires dense input here, but matrix has {X.shape[1]} features. "
            f"Reduce hash_dim or increase max_dense_features intentionally."
        )
    if sparse.issparse(X):
        return X.toarray()
    return np.asarray(X)
