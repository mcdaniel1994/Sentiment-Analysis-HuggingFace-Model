# Review Sentiment Analysis

This project analyzes 500 Harbor House Café reviews, classifies their written sentiment as positive, neutral, or negative, and compares that result with the business's 4.5-star average.

See the [process flow](PROCESS_FLOW.md) for an end-to-end Mermaid diagram and [implementation plan](IMPLEMENTATION_PLAN.md) for the architecture and acceptance criteria.

## Model decision

The challenge names `prajjwoll/bert-mini`, which is not a published Hugging Face identifier. The similarly named `prajjwal1/bert-mini` is a base encoder without a trained sentiment-classification head. Using it directly for sentiment would produce predictions from newly initialized task weights.

This implementation therefore uses the MNLI-trained BERT Mini derivative `prajjwal1/bert-mini-mnli` as a zero-shot classifier. Both the model ID and immutable revision are fixed in code:

```text
prajjwal1/bert-mini-mnli@2793a188a2d6f995f9e6a5f73d9dd8b7a3a3aaa6
```

No model training or fine-tuning is performed. The first run downloads the model to the normal Hugging Face cache; weights are not stored in this repository.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --frozen
```

The project is fixed to Python 3.12. `uv` can install that interpreter when it is not already available.

## Run the analysis

From the repository root:

```bash
uv run sentiment-analysis \
  --input data/reviews.csv \
  --predictions results/predictions.csv \
  --summary results/summary.json \
  --manual-review results/manual-review.csv
```

The defaults match those paths, so `uv run sentiment-analysis` is equivalent. Invalid input produces a concise error, exits non-zero, and does not publish partial artifacts.

Outputs:

- `results/predictions.csv`: every source review, rating sentiment, model label, all three ranking scores, and agreement status.
- `results/summary.json`: distributions, agreement, confusion matrix, disagreement counts, duplicate statistics, and model provenance.
- `results/manual-review.csv`: a deterministic 20-review stratified sanity check with completed human judgments.
- `reports/sentiment-analysis-report.md`: the client-facing conclusion and limitations.

The output scores are relative zero-shot ranking scores across the three candidate labels. They are not calibrated probabilities.

## Tests

Run the fast test suite without downloading the model:

```bash
uv run pytest
```

Run the optional pinned-model smoke test after the pinned checkpoint is available in the local cache:

```bash
RUN_MODEL_SMOKE_TEST=1 uv run pytest -m model_smoke
```

## Repository architecture

The `src/sentiment_analysis` package separates the CLI, configuration, input/output validation, inference, metrics, sampling, and orchestration. Tests replace the classifier with a deterministic fake so workflow behavior can be verified independently of network access and model speed.
