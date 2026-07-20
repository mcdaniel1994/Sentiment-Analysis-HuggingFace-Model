"""Deterministic manual-review sample selection."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from sentiment_analysis.config import SENTIMENT_LABELS

VALID_ASSESSMENTS = {"correct", "questionable", "incorrect"}


def select_manual_review(
    rows: Sequence[dict[str, Any]],
    existing_annotations: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Select four cases per star level, emphasizing uncertain predictions."""
    annotations = existing_annotations or {}
    selected: list[dict[str, Any]] = []

    for rating in range(1, 6):
        group = [row for row in rows if row["rating"] == rating]
        if len(group) < 4:
            raise ValueError(f"rating {rating} has fewer than four rows for manual review")

        uncertain = sorted(
            group, key=lambda row: (float(row["prediction_score"]), int(row["review_id"]))
        )[:2]
        uncertain_ids = {row["review_id"] for row in uncertain}
        remaining = sorted(
            (row for row in group if row["review_id"] not in uncertain_ids),
            key=lambda row: int(row["review_id"]),
        )
        last = len(remaining) - 1
        systematic = [remaining[last // 3], remaining[(2 * last) // 3]]

        for row in sorted([*uncertain, *systematic], key=lambda item: int(item["review_id"])):
            annotation = annotations.get(row["review_id"], {})
            enriched = dict(row)
            enriched.update(
                {
                    "human_sentiment": annotation.get("human_sentiment", ""),
                    "assessment": annotation.get("assessment", ""),
                    "notes": annotation.get("notes", ""),
                }
            )
            selected.append(enriched)
    return selected


def validate_completed_manual_review(rows: Sequence[Mapping[str, Any]]) -> None:
    """Validate the controlled human-review fields before publication."""
    if len(rows) != 20:
        raise ValueError(f"manual review must contain exactly 20 rows; received {len(rows)}")
    for row in rows:
        if row.get("human_sentiment") not in SENTIMENT_LABELS:
            raise ValueError(f"review {row.get('review_id')}: invalid human_sentiment")
        if row.get("assessment") not in VALID_ASSESSMENTS:
            raise ValueError(f"review {row.get('review_id')}: invalid assessment")
        if not str(row.get("notes", "")).strip():
            raise ValueError(f"review {row.get('review_id')}: notes are required")


def summarize_manual_review(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return publication metrics when annotations are complete."""
    complete = all(
        row.get("human_sentiment") in SENTIMENT_LABELS
        and row.get("assessment") in VALID_ASSESSMENTS
        and str(row.get("notes", "")).strip()
        for row in rows
    )
    summary: dict[str, Any] = {"sample_size": len(rows), "status": "pending"}
    if not complete:
        return summary

    validate_completed_manual_review(rows)
    assessments = Counter(str(row["assessment"]) for row in rows)
    human_labels = Counter(str(row["human_sentiment"]) for row in rows)
    summary.update(
        {
            "status": "complete",
            "assessment_counts": {
                label: assessments.get(label, 0)
                for label in ("correct", "questionable", "incorrect")
            },
            "human_sentiment_counts": {
                label: human_labels.get(label, 0) for label in SENTIMENT_LABELS
            },
        }
    )
    return summary
