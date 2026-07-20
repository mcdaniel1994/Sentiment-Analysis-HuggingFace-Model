"""Aggregate rating and model comparison metrics."""

from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Any, Sequence

from sentiment_analysis.config import MODEL_ID, MODEL_REVISION, SENTIMENT_LABELS


def build_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build deterministic, JSON-ready analysis metrics."""
    total = len(rows)
    if total == 0:
        raise ValueError("cannot summarize zero predictions")

    rating_counts = Counter(row["rating_sentiment"] for row in rows)
    model_counts = Counter(row["predicted_sentiment"] for row in rows)
    agreement_count = sum(bool(row["rating_model_agreement"]) for row in rows)
    confusion = {
        rating_label: {
            model_label: sum(
                row["rating_sentiment"] == rating_label
                and row["predicted_sentiment"] == model_label
                for row in rows
            )
            for model_label in SENTIMENT_LABELS
        }
        for rating_label in SENTIMENT_LABELS
    }
    disagreements_by_rating = {
        str(rating): sum(
            row["rating"] == rating and not row["rating_model_agreement"]
            for row in rows
        )
        for rating in range(1, 6)
    }
    text_counts = Counter(row["review_text"] for row in rows)
    prediction_scores = [float(row["prediction_score"]) for row in rows]
    score_margins = []
    for row in rows:
        ordered_scores = sorted(
            (float(row[f"{label}_score"]) for label in SENTIMENT_LABELS), reverse=True
        )
        score_margins.append(ordered_scores[0] - ordered_scores[1])

    return {
        "review_count": total,
        "mean_rating": round(sum(row["rating"] for row in rows) / total, 2),
        "rating_sentiment": _distribution(rating_counts, total),
        "model_sentiment": _distribution(model_counts, total),
        "agreement": {
            "count": agreement_count,
            "percentage": round(agreement_count * 100 / total, 2),
        },
        "confusion_matrix": confusion,
        "disagreements_by_star_rating": disagreements_by_rating,
        "data_quality": {
            "unique_review_texts": len(text_counts),
            "duplicate_rows_beyond_first": total - len(text_counts),
            "duplicate_text_groups": sum(count > 1 for count in text_counts.values()),
        },
        "prediction_diagnostics": {
            "mean_top_score": round(mean(prediction_scores), 4),
            "median_top_score": round(median(prediction_scores), 4),
            "minimum_top_score": round(min(prediction_scores), 4),
            "maximum_top_score": round(max(prediction_scores), 4),
            "top_score_below_0_4_count": sum(score < 0.4 for score in prediction_scores),
            "mean_top_two_margin": round(mean(score_margins), 4),
            "median_top_two_margin": round(median(score_margins), 4),
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "task": "zero-shot-classification",
            "candidate_labels": list(SENTIMENT_LABELS),
            "score_interpretation": "relative ranking scores, not calibrated probabilities",
        },
    }


def _distribution(counts: Counter[str], total: int) -> dict[str, dict[str, float | int]]:
    return {
        label: {
            "count": counts.get(label, 0),
            "percentage": round(counts.get(label, 0) * 100 / total, 2),
        }
        for label in SENTIMENT_LABELS
    }
