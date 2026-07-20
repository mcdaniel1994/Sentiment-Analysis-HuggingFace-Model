import csv
from pathlib import Path

import pytest

from sentiment_analysis.data_io import DataValidationError, load_reviews


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames=None) -> None:
    names = fieldnames or ["review_id", "rating", "review_text"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def test_load_reviews_preserves_order_and_types(tmp_path: Path) -> None:
    path = tmp_path / "reviews.csv"
    write_csv(
        path,
        [
            {"review_id": "2", "rating": "5", "review_text": " Great. "},
            {"review_id": "1", "rating": "2", "review_text": "Bad."},
        ],
    )

    assert load_reviews(path) == [
        {"review_id": "2", "rating": 5, "review_text": "Great."},
        {"review_id": "1", "rating": 2, "review_text": "Bad."},
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"review_id": "1", "rating": "0", "review_text": "Bad."}], "between 1 and 5"),
        ([{"review_id": "1", "rating": "x", "review_text": "Bad."}], "must be an integer"),
        ([{"review_id": "1", "rating": "3", "review_text": " "}], "review_text is blank"),
        (
            [
                {"review_id": "1", "rating": "3", "review_text": "One"},
                {"review_id": "1", "rating": "4", "review_text": "Two"},
            ],
            "duplicate review_id",
        ),
    ],
)
def test_load_reviews_rejects_invalid_rows(tmp_path: Path, rows, message: str) -> None:
    path = tmp_path / "reviews.csv"
    write_csv(path, rows)
    with pytest.raises(DataValidationError, match=message):
        load_reviews(path)


def test_load_reviews_rejects_missing_required_column(tmp_path: Path) -> None:
    path = tmp_path / "reviews.csv"
    write_csv(path, [{"review_id": "1", "rating": "5"}], ["review_id", "rating"])
    with pytest.raises(DataValidationError, match="review_text"):
        load_reviews(path)

