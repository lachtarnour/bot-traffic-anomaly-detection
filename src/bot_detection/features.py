from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureMetadata:
    numeric_columns: list[str] = field(default_factory=list)
    boolean_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    generated_datetime_columns: list[str] = field(default_factory=list)
    frequency_columns: list[str] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    output_dimension: int | None = None


class FeaturePreprocessor:
    """Preprocess heterogeneous web-log features.

    The transformer returns a scipy sparse matrix. Numerical, boolean and
    datetime-derived features are scaled; high-cardinality categorical fields
    are represented with bounded feature hashing and optional frequency
    encoding.
    """

    def __init__(
        self,
        hash_dim: int = 512,
        use_frequency_encoding: bool = True,
        datetime_threshold: float = 0.75,
        max_text_length: int = 500,
        exclude_columns: list[str] | None = None,
    ) -> None:
        self.hash_dim = int(hash_dim)
        self.use_frequency_encoding = bool(use_frequency_encoding)
        self.datetime_threshold = float(datetime_threshold)
        self.max_text_length = int(max_text_length)
        self.exclude_columns = {str(c).lower() for c in (exclude_columns or [])}

        self.metadata = FeatureMetadata()
        self.numeric_imputer = SimpleImputer(strategy="median")
        self.numeric_scaler = StandardScaler(with_mean=False)
        self.datetime_imputer: SimpleImputer | None = None
        self.datetime_scaler: StandardScaler | None = None
        self.freq_imputer: SimpleImputer | None = None
        self.freq_scaler: StandardScaler | None = None
        self.freq_maps: dict[str, dict[str, float]] = {}
        self.feature_hasher = FeatureHasher(n_features=max(1, self.hash_dim), input_type="dict")
        self.fitted_ = False

    def fit_transform(self, X: pd.DataFrame):
        self.fit(X)
        return self.transform(X)

    def fit(self, X: pd.DataFrame) -> "FeaturePreprocessor":
        X_clean = self._prepare_input(X)
        self._infer_columns(X_clean)

        blocks = [
            self._build_numeric_block(X_clean, fit=True),
            self._build_datetime_block(X_clean, fit=True),
            self._build_boolean_block(X_clean),
            self._build_frequency_block(X_clean, fit=True),
            self._build_hash_block(X_clean),
        ]
        self.metadata.output_dimension = sum(block.shape[1] for block in blocks)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame):
        if not self.fitted_:
            raise RuntimeError("FeaturePreprocessor must be fitted before transform().")
        X_clean = self._prepare_input(X)
        blocks = [
            self._build_numeric_block(X_clean, fit=False),
            self._build_datetime_block(X_clean, fit=False),
            self._build_boolean_block(X_clean),
            self._build_frequency_block(X_clean, fit=False),
            self._build_hash_block(X_clean),
        ]
        blocks = [block for block in blocks if block.shape[1] > 0]
        if not blocks:
            return sparse.csr_matrix((len(X), 0))
        return sparse.hstack(blocks, format="csr")

    def _prepare_input(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        excluded = [c for c in X.columns if str(c).lower() in self.exclude_columns]
        if excluded:
            X = X.drop(columns=excluded)
            self.metadata.dropped_columns = sorted(set(self.metadata.dropped_columns + excluded))
        return X

    def _infer_columns(self, X: pd.DataFrame) -> None:
        numeric_cols: list[str] = []
        bool_cols: list[str] = []
        datetime_cols: list[str] = []
        categorical_cols: list[str] = []

        for col in X.columns:
            series = X[col]
            if pd.api.types.is_bool_dtype(series):
                bool_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(series):
                numeric_cols.append(col)
                continue
            if self._looks_like_boolean(series):
                bool_cols.append(col)
                continue

            parsed = self._parse_datetime_series(series)
            valid_ratio = float(parsed.notna().mean()) if len(parsed) else 0.0
            lower_col = str(col).lower()
            name_suggests_datetime = any(
                token in lower_col for token in ["time", "date", "timestamp", "created", "updated", "seen"]
            )
            if valid_ratio >= self.datetime_threshold and name_suggests_datetime:
                datetime_cols.append(col)
            else:
                categorical_cols.append(col)

        self.metadata.numeric_columns = numeric_cols
        self.metadata.boolean_columns = bool_cols
        self.metadata.datetime_columns = datetime_cols
        self.metadata.categorical_columns = categorical_cols

    def _build_numeric_block(self, X: pd.DataFrame, fit: bool):
        cols = self.metadata.numeric_columns
        if not cols:
            return sparse.csr_matrix((len(X), 0))
        block = X.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
        if fit:
            arr = self.numeric_imputer.fit_transform(block)
            arr = self.numeric_scaler.fit_transform(arr)
        else:
            arr = self.numeric_imputer.transform(block)
            arr = self.numeric_scaler.transform(arr)
        return sparse.csr_matrix(arr)

    def _build_boolean_block(self, X: pd.DataFrame):
        cols = self.metadata.boolean_columns
        if not cols:
            return sparse.csr_matrix((len(X), 0))
        block = pd.DataFrame(index=X.index)
        for col in cols:
            block[col] = X.get(col, pd.Series(index=X.index, dtype=object)).map(self._to_bool).astype(float)
        return sparse.csr_matrix(block.to_numpy())

    def _build_datetime_block(self, X: pd.DataFrame, fit: bool):
        cols = self.metadata.datetime_columns
        if not cols:
            return sparse.csr_matrix((len(X), 0))

        generated: list[pd.DataFrame] = []
        names: list[str] = []
        for col in cols:
            parsed = self._parse_datetime_series(X.get(col, pd.Series(index=X.index, dtype=object)))
            unix_seconds = pd.Series(np.nan, index=parsed.index, dtype=float)
            valid_mask = parsed.notna()
            if valid_mask.any():
                unix_seconds.loc[valid_mask] = parsed.loc[valid_mask].astype("int64") / 1e9
            features = pd.DataFrame(
                {
                    f"{col}__hour": parsed.dt.hour,
                    f"{col}__dayofweek": parsed.dt.dayofweek,
                    f"{col}__month": parsed.dt.month,
                    f"{col}__is_weekend": parsed.dt.dayofweek.isin([5, 6]).astype(float),
                    f"{col}__timestamp": unix_seconds,
                },
                index=X.index,
            )
            generated.append(features)
            names.extend(features.columns.tolist())

        block = pd.concat(generated, axis=1).apply(pd.to_numeric, errors="coerce")
        if fit:
            self.datetime_imputer = SimpleImputer(strategy="median")
            self.datetime_scaler = StandardScaler(with_mean=False)
            arr = self.datetime_imputer.fit_transform(block)
            arr = self.datetime_scaler.fit_transform(arr)
            self.metadata.generated_datetime_columns = names
        else:
            if self.datetime_imputer is None or self.datetime_scaler is None:
                raise RuntimeError("Datetime transformers are not fitted.")
            arr = self.datetime_imputer.transform(block)
            arr = self.datetime_scaler.transform(arr)
        return sparse.csr_matrix(arr)

    def _build_frequency_block(self, X: pd.DataFrame, fit: bool):
        if not self.use_frequency_encoding:
            return sparse.csr_matrix((len(X), 0))
        cols = self.metadata.categorical_columns
        if not cols:
            return sparse.csr_matrix((len(X), 0))

        blocks: list[np.ndarray] = []
        freq_cols: list[str] = []
        for col in cols:
            values = self._stringify_series(X.get(col, pd.Series(index=X.index, dtype=object)))
            if fit:
                self.freq_maps[col] = values.value_counts(normalize=True, dropna=False).to_dict()
            freqs = self.freq_maps.get(col, {})
            blocks.append(values.map(freqs).fillna(0.0).astype(float).to_numpy().reshape(-1, 1))
            freq_cols.append(f"{col}__freq")

        arr = np.hstack(blocks) if blocks else np.empty((len(X), 0))
        if fit:
            self.metadata.frequency_columns = freq_cols
            self.freq_imputer = SimpleImputer(strategy="constant", fill_value=0.0)
            self.freq_scaler = StandardScaler(with_mean=False)
            arr = self.freq_imputer.fit_transform(arr)
            arr = self.freq_scaler.fit_transform(arr)
        else:
            if self.freq_imputer is None or self.freq_scaler is None:
                raise RuntimeError("Frequency encoders are not fitted.")
            arr = self.freq_imputer.transform(arr)
            arr = self.freq_scaler.transform(arr)
        return sparse.csr_matrix(arr)

    def _build_hash_block(self, X: pd.DataFrame):
        cols = self.metadata.categorical_columns
        if not cols or self.hash_dim <= 0:
            return sparse.csr_matrix((len(X), 0))
        records: list[dict[str, float]] = []
        for row in X.reindex(columns=cols).itertuples(index=False, name=None):
            features = {f"{col}={self._safe_string(value)}": 1.0 for col, value in zip(cols, row)}
            records.append(features)
        return self.feature_hasher.transform(records)

    def _looks_like_boolean(self, series: pd.Series) -> bool:
        non_null = series.dropna().astype(str).str.strip().str.lower()
        if non_null.empty:
            return False
        return set(non_null.unique()).issubset({"true", "false", "0", "1", "yes", "no"})

    def _to_bool(self, value: Any) -> bool:
        if self._is_missing(value):
            return False
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        return text in {"true", "1", "yes"}

    def _parse_datetime_series(self, series: pd.Series) -> pd.Series:
        # Pandas >=2 supports format="mixed" and handles heterogeneous ISO strings well.
        try:
            return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
        except TypeError:
            return pd.to_datetime(series, errors="coerce", utc=True)

    def _stringify_series(self, series: pd.Series) -> pd.Series:
        return series.map(self._safe_string).fillna("__MISSING__")

    def _safe_string(self, value: Any) -> str:
        if self._is_missing(value):
            return "__MISSING__"
        if isinstance(value, (dict, list, tuple, set)):
            try:
                text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
            except TypeError:
                text = str(value)
        else:
            text = str(value)
        return text[: self.max_text_length]

    def _is_missing(self, value: Any) -> bool:
        if value is None:
            return True
        try:
            result = pd.isna(value)
            if isinstance(result, (bool, np.bool_)):
                return bool(result)
            return False
        except (TypeError, ValueError):
            return False
