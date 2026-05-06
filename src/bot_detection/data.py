from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

OBJECT_ID_RE = re.compile(r"ObjectId\(['\"]?([^'\")]+)['\"]?\)")
ISO_DATE_RE = re.compile(r"ISODate\(['\"]?([^'\")]+)['\"]?\)")

COMMON_TARGET_COLUMNS = [
    "label",
    "target",
    "class",
    "is_bot",
    "bot",
    "is_anomaly",
    "anomaly",
    "fraud",
    "malicious",
    "verdict",
]

DEFAULT_POSITIVE_VALUES = [
    1,
    True,
    "1",
    "true",
    "bot",
    "anomaly",
    "fraud",
    "malicious",
    "yes",
    "bad",
    "attack",
    "suspicious",
]


def _convert_extended_number(value: Any) -> Any:
    """Convert MongoDB extended numeric wrappers when possible."""
    try:
        if isinstance(value, str) and "." not in value:
            return int(value)
        return float(value)
    except (TypeError, ValueError):
        return value


def normalize_mongo_value(value: Any) -> Any:
    """Convert common MongoDB export wrappers to plain Python values.

    Supported wrappers include ObjectId(...), ISODate(...), $oid, $date,
    $numberLong, $numberInt and $numberDouble.
    """
    if isinstance(value, dict):
        keys = set(value.keys())
        if keys == {"$oid"}:
            return value["$oid"]
        if keys == {"$date"}:
            return normalize_mongo_value(value["$date"])
        if keys == {"$numberLong"}:
            return _convert_extended_number(value["$numberLong"])
        if keys == {"$numberInt"}:
            return _convert_extended_number(value["$numberInt"])
        if keys == {"$numberDouble"}:
            return _convert_extended_number(value["$numberDouble"])
        return {k: normalize_mongo_value(v) for k, v in value.items()}

    if isinstance(value, list):
        return [normalize_mongo_value(v) for v in value]

    if isinstance(value, str):
        stripped = value.strip()
        object_match = OBJECT_ID_RE.fullmatch(stripped)
        if object_match:
            return object_match.group(1)
        date_match = ISO_DATE_RE.fullmatch(stripped)
        if date_match:
            return date_match.group(1)

    return value


def _load_json_array_or_object(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            data = data["data"]
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array or object in {path}, got {type(data)!r}")
    return [normalize_mongo_value(item) for item in data]


def _load_json_lines(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip().rstrip(",")
            if not line or line in {"[", "]"}:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON line {line_no} in {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object at line {line_no} in {path}")
            rows.append(normalize_mongo_value(obj))
    return rows


def load_json_dump(path: str | Path) -> pd.DataFrame:
    """Load and flatten JSON, JSONL or MongoDB-like JSON export.

    Nested documents are flattened with dot-separated column names.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    try:
        records = _load_json_array_or_object(path)
    except json.JSONDecodeError:
        records = _load_json_lines(path)

    if not records:
        return pd.DataFrame()
    return pd.json_normalize(records, sep=".")


def infer_target_column(df: pd.DataFrame) -> str | None:
    """Infer a target/label column from common naming conventions."""
    lower_to_original = {str(col).lower(): col for col in df.columns}
    for candidate in COMMON_TARGET_COLUMNS:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    for col in df.columns:
        lower = str(col).lower()
        if lower.endswith((".label", ".target", ".is_bot", ".verdict")):
            return col
    return None


def split_features_target(
    df: pd.DataFrame,
    target_column: str | None = None,
    positive_values: list[Any] | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, str | None]:
    """Split a dataframe into feature matrix and optional binary target."""
    if target_column is None:
        target_column = infer_target_column(df)
    if target_column is None or target_column not in df.columns:
        return df.copy(), None, None

    y_raw = df[target_column]
    X = df.drop(columns=[target_column])
    positive_values = positive_values or DEFAULT_POSITIVE_VALUES
    positive_set = {str(v).strip().lower() for v in positive_values}

    if pd.api.types.is_bool_dtype(y_raw):
        y = y_raw.astype(int)
    elif pd.api.types.is_numeric_dtype(y_raw):
        y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int)
    else:
        y = y_raw.astype(str).str.strip().str.lower().isin(positive_set).astype(int)
    return X, y, target_column


def drop_useless_columns(
    df: pd.DataFrame,
    drop_empty: bool = True,
    drop_constant: bool = True,
) -> pd.DataFrame:
    """Drop fully empty columns and columns with a single unique value."""
    out = df.copy()
    if drop_empty:
        out = out.dropna(axis=1, how="all")
    if drop_constant and not out.empty:
        nunique = out.nunique(dropna=False)
        constant_cols = nunique[nunique <= 1].index.tolist()
        if constant_cols:
            out = out.drop(columns=constant_cols)
    return out
