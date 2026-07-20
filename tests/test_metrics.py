import pytest

from sentiment_analysis.config import rating_to_sentiment
from sentiment_analysis.metrics import build_summary


@pytest.mark.parametrize(
    ("rating", "expected"),
    [(1, "negative"), (2, "negative"), (3, "neutral"), (4, "positive"), (5, "positive")],
)
def test_rating_to_sentiment(rating: int, expected: str) -> None:
    assert rating_to_sentiment(rating) == expected


def test_build_summary_counts_agreement_confusion_and_duplicates() -> None:
    rows = [
        {
            "review_id": "1",
            "rating": 5,
            "review_text": "Same",
            "rating_sentiment": "positive",
            "predicted_sentiment": "positive",
            "rating_model_agreement": True,
            "negative_score": 0.1,
            "neutral_score": 0.2,
            "positive_score": 0.7,
            "prediction_score": 0.7,
        },
        {
            "review_id": "2",
            "rating": 3,
            "review_text": "Same",
            "rating_sentiment": "neutral",
            "predicted_sentiment": "negative",
            "rating_model_agreement": False,
            "negative_score": 0.5,
            "neutral_score": 0.3,
            "positive_score": 0.2,
            "prediction_score": 0.5,
        },
    ]
    summary = build_summary(rows)

    assert summary["review_count"] == 2
    assert summary["mean_rating"] == 4.0
    assert summary["agreement"] == {"count": 1, "percentage": 50.0}
    assert summary["confusion_matrix"]["neutral"]["negative"] == 1
    assert summary["data_quality"]["duplicate_rows_beyond_first"] == 1
    assert summary["prediction_diagnostics"]["mean_top_score"] == 0.6
