"""End-to-end orchestration independent of command-line concerns."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sentiment_analysis.config import (
    BATCH_SIZE,
    MANUAL_REVIEW_COLUMNS,
    PREDICTION_COLUMNS,
    rating_to_sentiment,
)
from sentiment_analysis.data_io import (
    load_manual_annotations,
    load_reviews,
    write_artifacts_atomically,
)
from sentiment_analysis.inference import Classifier, predict_sentiments
from sentiment_analysis.metrics import build_summary
from sentiment_analysis.sampling import select_manual_review, summarize_manual_review


def run_analysis(
    *,
    input_path: Path,
    predictions_path: Path,
    summary_path: Path,
    manual_review_path: Path,
    batch_size: int = BATCH_SIZE,
    classifier: Classifier | None = None,
) -> dict[str, Any]:
    """Validate, infer, analyze, and publish all machine-generated artifacts."""
    reviews = load_reviews(input_path)
    predictions = predict_sentiments(
        [row["review_text"] for row in reviews],
        classifier=classifier,
        batch_size=batch_size,
    )

    enriched: list[dict[str, Any]] = []
    for review, prediction in zip(reviews, predictions, strict=True):
        rating_sentiment = rating_to_sentiment(review["rating"])
        predicted_sentiment = str(prediction["predicted_sentiment"])
        enriched.append(
            {
                **review,
                "rating_sentiment": rating_sentiment,
                **prediction,
                "rating_model_agreement": rating_sentiment == predicted_sentiment,
            }
        )

    summary = build_summary(enriched)
    annotations = load_manual_annotations(manual_review_path)
    manual_review = select_manual_review(enriched, annotations)
    summary["manual_review"] = summarize_manual_review(manual_review)
    write_artifacts_atomically(
        csv_outputs=(
            (predictions_path, enriched, PREDICTION_COLUMNS),
            (manual_review_path, manual_review, MANUAL_REVIEW_COLUMNS),
        ),
        json_outputs=((summary_path, summary),),
    )
    return summary
