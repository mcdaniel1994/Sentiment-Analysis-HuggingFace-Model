from sentiment_analysis.sampling import (
    select_manual_review,
    summarize_manual_review,
    validate_completed_manual_review,
)


def make_rows():
    return [
        {
            "review_id": str(rating * 100 + index),
            "rating": rating,
            "prediction_score": 0.3 + index / 100,
            "predicted_sentiment": "neutral",
        }
        for rating in range(1, 6)
        for index in range(10)
    ]


def test_manual_sample_has_four_deterministic_rows_per_rating() -> None:
    first = select_manual_review(make_rows())
    second = select_manual_review(list(reversed(make_rows())))

    assert [row["review_id"] for row in first] == [row["review_id"] for row in second]
    assert len(first) == 20
    assert {rating: sum(row["rating"] == rating for row in first) for rating in range(1, 6)} == {
        rating: 4 for rating in range(1, 6)
    }


def test_completed_manual_review_validation() -> None:
    rows = select_manual_review(make_rows())
    for row in rows:
        row.update(
            human_sentiment="neutral", assessment="correct", notes="Human review note."
        )
    validate_completed_manual_review(rows)
    assert summarize_manual_review(rows) == {
        "sample_size": 20,
        "status": "complete",
        "assessment_counts": {"correct": 20, "questionable": 0, "incorrect": 0},
        "human_sentiment_counts": {"negative": 0, "neutral": 20, "positive": 0},
    }
