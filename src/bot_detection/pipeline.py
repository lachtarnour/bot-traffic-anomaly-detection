from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from bot_detection.data import drop_useless_columns, load_json_dump, split_features_target
from bot_detection.evaluation import evaluate_scores, make_score_frame, score_summary
from bot_detection.features import FeaturePreprocessor
from bot_detection.models import fit_isolation_forest, fit_local_outlier_factor, fit_rrcf
from bot_detection.utils import ensure_parent_dir, get_logger, save_json, set_seed

logger = get_logger()


def run_pipeline(input_path: str | Path, config: dict[str, Any], output_path: str | Path) -> dict[str, Any]:
    """Run the full anomaly-detection experiment and persist artifacts."""
    random_state = int(config.get("random_state", 42))
    set_seed(random_state)

    preprocessing_cfg = config.get("preprocessing", {})
    model_cfg = config.get("models", {})
    eval_cfg = config.get("evaluation", {})

    logger.info("Loading data from %s", input_path)
    raw_df = load_json_dump(input_path)
    if raw_df.empty:
        raise ValueError("Input dataset is empty.")
    logger.info("Loaded dataframe with shape %s", raw_df.shape)

    df = drop_useless_columns(
        raw_df,
        drop_empty=bool(preprocessing_cfg.get("drop_empty_columns", True)),
        drop_constant=bool(preprocessing_cfg.get("drop_constant_columns", True)),
    )
    X_raw, y, target_col = split_features_target(
        df,
        target_column=config.get("target_column"),
        positive_values=eval_cfg.get("positive_label_values"),
    )
    logger.info("Target column: %s", target_col or "not found")

    preprocessor = FeaturePreprocessor(
        hash_dim=int(preprocessing_cfg.get("hash_dim", 512)),
        use_frequency_encoding=bool(preprocessing_cfg.get("use_frequency_encoding", True)),
        datetime_threshold=float(preprocessing_cfg.get("datetime_threshold", 0.75)),
        max_text_length=int(preprocessing_cfg.get("max_text_length", 500)),
        exclude_columns=preprocessing_cfg.get("exclude_columns", []),
    )
    X = preprocessor.fit_transform(X_raw)
    if X.shape[1] == 0:
        raise ValueError("No usable feature was produced after preprocessing.")
    logger.info("Feature matrix shape: %s", X.shape)

    results: dict[str, Any] = {
        "input_path": str(input_path),
        "n_rows": int(len(raw_df)),
        "n_columns_raw": int(raw_df.shape[1]),
        "n_columns_after_drop": int(df.shape[1]),
        "target_column": target_col,
        "feature_metadata": preprocessor.metadata.__dict__,
        "models": {},
    }
    model_scores = {}

    rrcf_cfg = model_cfg.get("rrcf", {})
    if rrcf_cfg.get("enabled", True):
        try:
            result = fit_rrcf(
                X,
                n_trees=int(rrcf_cfg.get("n_trees", 50)),
                tree_size=int(rrcf_cfg.get("tree_size", 256)),
                random_state=int(rrcf_cfg.get("random_state", random_state)),
                max_dense_features=int(rrcf_cfg.get("max_dense_features", 2048)),
            )
            _store_model_result(results, model_scores, result, y, eval_cfg)
        except Exception as exc:
            logger.warning("RRCF skipped: %s", exc)
            results["models"]["rrcf"] = {"error": str(exc)}

    iso_cfg = model_cfg.get("isolation_forest", {})
    if iso_cfg.get("enabled", True):
        result = fit_isolation_forest(
            X,
            n_estimators=int(iso_cfg.get("n_estimators", 300)),
            contamination=iso_cfg.get("contamination", "auto"),
            random_state=int(iso_cfg.get("random_state", random_state)),
        )
        _store_model_result(results, model_scores, result, y, eval_cfg)

    lof_cfg = model_cfg.get("local_outlier_factor", {})
    if lof_cfg.get("enabled", False):
        result = fit_local_outlier_factor(
            X,
            n_neighbors=int(lof_cfg.get("n_neighbors", 35)),
            contamination=lof_cfg.get("contamination", "auto"),
        )
        _store_model_result(results, model_scores, result, y, eval_cfg)

    if not model_scores:
        raise ValueError("No model produced scores. Enable at least one model in the config.")

    output_path = ensure_parent_dir(output_path)
    scores_path = output_path.with_name("experiment_scores.csv")
    preprocessor_path = output_path.parent / "models" / "preprocessor.joblib"
    ensure_parent_dir(preprocessor_path)

    score_frame = make_score_frame(raw_df, model_scores)
    if y is not None:
        score_frame["target"] = y.values
    score_frame.to_csv(scores_path, index=False)
    joblib.dump(preprocessor, preprocessor_path)

    results["scores_path"] = str(scores_path)
    results["preprocessor_path"] = str(preprocessor_path)
    save_json(results, output_path)
    logger.info("Saved results to %s", output_path)
    logger.info("Saved scores to %s", scores_path)
    return results


def _store_model_result(results, model_scores, result, y, eval_cfg) -> None:
    model_scores[result.name] = result.scores
    results["models"][result.name] = {
        "metadata": result.metadata,
        "score_summary": score_summary(result.scores),
    }
    if y is not None:
        results["models"][result.name]["metrics"] = evaluate_scores(
            y,
            result.scores,
            top_k_fraction=float(eval_cfg.get("top_k_fraction", 0.01)),
        )
