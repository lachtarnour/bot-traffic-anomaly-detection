# Bot Traffic Anomaly Detection

A clean, reproducible Python project for detecting suspicious bot-like behavior in heterogeneous web traffic logs.

This repository is designed as a public, portfolio-ready version of a bot-detection / anomaly-detection pipeline. It does **not** include any private or proprietary dataset. The included data is synthetic and only serves to validate the code path.

## Why this project matters

Bot detection is a realistic machine-learning problem because web traffic logs are noisy, heterogeneous and high-cardinality:

- categorical fields such as user agents, paths, countries, referrers or device identifiers;
- numerical indicators such as latency, status code and request frequency;
- timestamps with strong temporal patterns;
- incomplete or partially missing fields;
- labels that may be absent, delayed or imperfect.

The project therefore focuses on a robust anomaly-ranking pipeline rather than a single supervised classifier.

## Main features

- Load JSON, JSONL and MongoDB-like exports.
- Normalize common MongoDB wrappers such as `$oid`, `$date`, `$numberLong` and `ObjectId(...)`.
- Flatten nested web-log events into tabular features.
- Handle numerical, boolean, datetime and categorical fields automatically.
- Use feature hashing for high-cardinality categorical variables.
- Add frequency encoding as a lightweight behavioral signal.
- Train anomaly-detection models:
  - Isolation Forest as the reliable default baseline;
  - Robust Random Cut Forest when the optional `rrcf` package is installed;
  - Local Outlier Factor as an optional baseline.
- Evaluate with ROC-AUC, Average Precision, Precision@K and Recall@K when labels are available.
- Produce anomaly scores and ranks even when labels are unavailable.

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── config/default.yaml
├── data/
│   ├── raw/                 # ignored: place private/raw data here locally
│   └── processed/           # ignored: generated processed data
├── docs/
│   └── METHODOLOGY.md
├── examples/
│   └── sample_web_traffic.jsonl
├── outputs/                 # ignored: generated scores/models/results
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── make_submission.py
│   └── run_experiment.py
├── src/bot_detection/
│   ├── data.py
│   ├── evaluation.py
│   ├── features.py
│   ├── models.py
│   ├── pipeline.py
│   └── utils.py
├── tests/
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional RRCF backend:

```bash
python -m pip install -e ".[rrcf]"
```

If `rrcf` is not installed, the pipeline simply skips RRCF and keeps Isolation Forest as the default model.

## Quick demo

Run the project on the included small sample:

```bash
python scripts/run_experiment.py \
  --config config/default.yaml \
  --input examples/sample_web_traffic.jsonl \
  --output outputs/experiment_results.json

python scripts/make_submission.py \
  --input outputs/experiment_scores.csv \
  --output outputs/submission.csv
```

Generate a larger synthetic dataset and run the full demo:

```bash
make demo
```

Run tests:

```bash
make test
```

## Input format

The loader accepts:

1. JSONL: one JSON document per line;
2. JSON array: `[ {...}, {...} ]`;
3. a single JSON object;
4. MongoDB-like exports using extended JSON wrappers.

Example event:

```json
{
  "_id": {"$oid": "synthetic_000001"},
  "created_at": {"$date": "2026-01-01T10:00:00Z"},
  "request": {
    "ip_country": "FR",
    "user_agent": "Mozilla/5.0 Chrome/124 Safari/537.36",
    "path": "/login",
    "has_cookie": true
  },
  "response": {"status": 200, "latency_ms": 120.0},
  "features": {"request_count_1m": 3},
  "label": 0
}
```

Nested fields are flattened with dot notation, for example `request.user_agent` and `response.status`.

## Outputs

After an experiment, the pipeline writes:

- `outputs/experiment_results.json`: configuration summary, feature metadata, score summaries and metrics;
- `outputs/experiment_scores.csv`: row-level anomaly scores and ranks;
- `outputs/submission.csv`: compact sorted anomaly ranking;
- `outputs/models/preprocessor.joblib`: fitted preprocessing object.

Generated outputs are intentionally ignored by Git.

## Modeling notes

The default setup is intentionally conservative:

- **Isolation Forest** is enabled by default because it is stable, widely available and works well as a baseline for tabular anomaly detection.
- **RRCF** is optional because the Python package is not always installed and because dense conversion can be expensive with large hashed feature spaces.
- **Feature hashing** controls the dimensionality of high-cardinality fields. You can set `hash_dim: 0` in `config/default.yaml` to compare against a no-hash baseline.
- **Frequency encoding** adds a simple signal: rare user agents, paths or countries may be suspicious, depending on context.

## Suggested experiments

Useful experiments to add in future commits:

- compare `hash_dim` values: `0`, `64`, `128`, `512`, `1024`;
- add time-window aggregation per IP/session/user-agent;
- compare supervised models when reliable labels are available;
- add model explainability through permutation importance or SHAP on a supervised baseline;
- add streaming evaluation for RRCF-style online detection.

## Public-data disclaimer

This repository is safe to publish publicly: it contains only synthetic examples and reusable code. Do not commit real traffic logs, IP addresses, cookies, user identifiers or proprietary challenge datasets.
