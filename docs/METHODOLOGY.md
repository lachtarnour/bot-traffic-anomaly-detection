# Methodology

## Problem framing

The objective is to rank web-traffic events by suspiciousness. In many bot-detection settings, labels are incomplete or delayed, so the pipeline is built around anomaly detection rather than only supervised classification.

The project can still use labels when they exist. In that case, labels are used for evaluation, not for fitting the unsupervised models.

## Data loading

The input layer supports JSON, JSONL and MongoDB-like exports. Nested objects are flattened into dot-separated columns so that heterogeneous logs can be handled as a tabular dataset.

MongoDB-specific wrappers are normalized:

- `$oid` and `ObjectId(...)` become strings;
- `$date` and `ISODate(...)` become timestamp-like strings;
- `$numberLong`, `$numberInt` and `$numberDouble` become Python numbers when possible.

## Feature engineering

The preprocessor infers four groups of features:

1. numerical features;
2. boolean features;
3. datetime features;
4. categorical features.

Datetime columns are transformed into interpretable components: hour, day of week, month, weekend indicator and timestamp.

Categorical columns receive two representations:

- frequency encoding, which captures how common or rare a value is inside the dataset;
- feature hashing, which keeps high-cardinality fields bounded without building a massive one-hot vocabulary.

## Models

### Isolation Forest

Isolation Forest is the default baseline. It is suitable for tabular anomaly detection and does not require labels during training.

### Robust Random Cut Forest

RRCF is included as an optional backend. It is particularly relevant for anomaly detection and streaming-like settings, but the Python package is optional and dense conversion can become expensive with large hashed matrices.

### Local Outlier Factor

LOF is available as an optional local-density baseline.

## Evaluation

When labels are available, the pipeline reports:

- ROC-AUC;
- Average Precision;
- Precision@K;
- Recall@K;
- confusion counts at a top-score threshold.

Precision@K and Recall@K are especially useful because operational bot detection often depends on investigating the top-ranked suspicious events.

When labels are unavailable, the pipeline still returns anomaly scores, ranks and score distribution summaries.

## Limitations

This repository is a reproducible baseline, not a production bot-management system. Important production extensions would include:

- entity-level aggregation over IP/session/user-agent windows;
- online scoring and drift monitoring;
- supervised calibration when high-quality labels exist;
- adversarial robustness checks;
- privacy-preserving handling of identifiers and logs.
