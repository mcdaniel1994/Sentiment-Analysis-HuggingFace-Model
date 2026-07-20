# Sentiment Analysis Implementation Plan

## Summary

Build a reproducible Python 3.12 CLI that processes all 500 reviews with a pinned BERT Mini MNLI checkpoint, compares predicted sentiment with the 4.5-star rating profile, and produces committed prediction, manual-review, summary, and client-report artifacts.

Use `prajjwal1/bert-mini-mnli` at immutable revision `2793a188a2d6f995f9e6a5f73d9dd8b7a3a3aaa6`. Document that this replaces the misspelled, non-classification checkpoint in the challenge while staying within the BERT Mini family and avoiding fine-tuning.

## Repository architecture

```text
Sentiment-Analysis-HuggingFace-Model/
├── .gitignore
├── .python-version
├── IMPLEMENTATION_PLAN.md
├── PROCESS_FLOW.md
├── README.md
├── pyproject.toml
├── uv.lock
├── sentiment-analysis-challenge.md
├── data/reviews.csv
├── src/sentiment_analysis/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── data_io.py
│   ├── inference.py
│   ├── metrics.py
│   ├── sampling.py
│   └── workflow.py
├── tests/
├── results/
│   ├── predictions.csv
│   ├── summary.json
│   └── manual-review.csv
└── reports/sentiment-analysis-report.md
```

- `cli.py` owns arguments, user-facing errors, and exit codes.
- `config.py` owns immutable model, label, rating-map, and path settings.
- `data_io.py` validates input and atomically writes artifacts.
- `inference.py` loads the model once and performs batched classification.
- `metrics.py` calculates comparison and data-quality statistics.
- `sampling.py` selects the deterministic 20-review sample.
- `workflow.py` coordinates the lower-level modules.

## Implementation

- Use uv, Python 3.12, exact dependency pins, and a committed lockfile.
- Expose `uv run sentiment-analysis` with configurable input and artifact paths.
- Reject missing columns, missing or duplicate IDs, blank text, and invalid ratings.
- Load the tokenizer and model once on CPU at the pinned revision.
- Name the checkpoint's MNLI labels explicitly, then classify negative, neutral, and positive sentiment with the template `This review expresses {} sentiment.`
- Process in batches of 16, preserve order, store all ranking scores, and map ratings as 1–2 negative, 3 neutral, and 4–5 positive.
- Generate predictions, summary, and manual-review artifacts atomically.
- Manually assess four reviews per star rating and publish a plain-language client report with quantitative comparisons, specific reviewed examples, and limitations.
- Keep the source brief and dataset unchanged and model weights outside Git.

## Tests and acceptance criteria

- Unit-test validation, rating mapping, inference orchestration, score normalization, metrics, duplicate detection, deterministic sampling, and atomic failure behavior.
- Keep model-independent tests fast with a fake classifier and provide a separately marked real-model smoke test.
- Verify 500 ordered predictions, allowed labels, normalized scores, a 4.50 rating mean, a 432/38/30 rating baseline, and 20 completed human judgments.
- Verify every figure in the report against the machine-readable summary and confirm a cached rerun produces stable artifacts.

## Assumptions

- The nested directory containing this file is the project and Git root.
- The deliverable is a CPU-compatible CLI and report, not a notebook or service.
- Duplicate reviews remain because all 500 submitted rows must be analyzed.
- Model output is model-assisted evidence, not definitive ground truth.
- No training or fine-tuning is performed.

