"""Pinned BERT Mini MNLI loading and batched sentiment inference."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sentiment_analysis.config import (
    BATCH_SIZE,
    HYPOTHESIS_TEMPLATE,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_TASK,
    NLI_ID_TO_LABEL,
    NLI_LABEL_TO_ID,
    SENTIMENT_LABELS,
)

Classifier = Callable[..., Any]


def build_classifier(*, local_files_only: bool = False) -> Classifier:
    """Load the pinned tokenizer and model once and return a CPU pipeline."""
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        pipeline,
    )

    config = AutoConfig.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only
    )
    config.id2label = NLI_ID_TO_LABEL
    config.label2id = NLI_LABEL_TO_ID
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only
    )
    tokenizer.model_max_length = 512
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        config=config,
        local_files_only=local_files_only,
    )
    return pipeline(MODEL_TASK, model=model, tokenizer=tokenizer, device=-1)


def predict_sentiments(
    texts: Sequence[str],
    *,
    classifier: Classifier | None = None,
    batch_size: int = BATCH_SIZE,
) -> list[dict[str, float | str]]:
    """Predict three-way sentiment in deterministic input order."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    active_classifier = classifier or build_classifier()
    predictions: list[dict[str, float | str]] = []

    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        raw_batch = active_classifier(
            batch,
            candidate_labels=list(SENTIMENT_LABELS),
            hypothesis_template=HYPOTHESIS_TEMPLATE,
            multi_label=False,
            batch_size=batch_size,
            truncation=True,
        )
        if isinstance(raw_batch, dict):
            raw_batch = [raw_batch]
        if len(raw_batch) != len(batch):
            raise RuntimeError(
                f"classifier returned {len(raw_batch)} results for {len(batch)} reviews"
            )
        predictions.extend(_normalize_prediction(item) for item in raw_batch)

    return predictions


def _normalize_prediction(raw: dict[str, Any]) -> dict[str, float | str]:
    labels = raw.get("labels", [])
    scores = raw.get("scores", [])
    if len(labels) != len(SENTIMENT_LABELS) or len(scores) != len(SENTIMENT_LABELS):
        raise RuntimeError("classifier did not return all three sentiment labels and scores")

    by_label = {str(label).lower(): float(score) for label, score in zip(labels, scores)}
    missing = set(SENTIMENT_LABELS) - set(by_label)
    if missing:
        raise RuntimeError(
            "classifier returned unexpected labels; missing " + ", ".join(sorted(missing))
        )
    total = sum(by_label.values())
    if total <= 0:
        raise RuntimeError("classifier returned non-positive total score")
    normalized = {label: by_label[label] / total for label in SENTIMENT_LABELS}
    predicted = max(SENTIMENT_LABELS, key=lambda label: normalized[label])
    return {
        "predicted_sentiment": predicted,
        "negative_score": normalized["negative"],
        "neutral_score": normalized["neutral"],
        "positive_score": normalized["positive"],
        "prediction_score": normalized[predicted],
    }
