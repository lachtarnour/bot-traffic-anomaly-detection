.PHONY: install test demo clean

install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

test:
	python -m pytest

demo:
	python scripts/generate_synthetic_data.py --output examples/synthetic_web_traffic.jsonl --n 1000 --bot-rate 0.08
	python scripts/run_experiment.py --config config/default.yaml --input examples/synthetic_web_traffic.jsonl --output outputs/experiment_results.json
	python scripts/make_submission.py --input outputs/experiment_scores.csv --output outputs/submission.csv

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ outputs/experiment_results.json outputs/experiment_scores.csv outputs/submission.csv outputs/models/preprocessor.joblib
