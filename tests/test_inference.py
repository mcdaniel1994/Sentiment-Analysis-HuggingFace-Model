import os

import pytest

from sentiment_analysis.config import NLI_ID_TO_LABEL
from sentiment_analysis.inference import build_classifier, predict_sentiments


class FakeClassifier:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        results = []
        for index, text in enumerate(texts):
            if "great" in text.lower():
                labels, scores = ["positive", "neutral", "negative"], [0.8, 0.15, 0.05]
            else:
                labels, scores = ["negative", "neutral", "positive"], [0.7, 0.2, 0.1]
            results.append({"sequence": text, "labels": labels, "scores": scores})
        return results


def test_checkpoint_nli_label_order_is_explicit() -> None:
    assert NLI_ID_TO_LABEL == {0: "contradiction", 1: "entailment", 2: "neutral"}


def test_predict_sentiments_batches_and_preserves_order() -> None:
    classifier = FakeClassifier()
    output = predict_sentiments(
        ["Great one", "Bad one", "Great two"], classifier=classifier, batch_size=2
    )

    assert classifier.calls == [["Great one", "Bad one"], ["Great two"]]
    assert [row["predicted_sentiment"] for row in output] == [
        "positive",
        "negative",
        "positive",
    ]
    assert all(
        sum(row[f"{label}_score"] for label in ("negative", "neutral", "positive"))
        == pytest.approx(1.0)
        for row in output
    )


def test_predict_sentiments_rejects_incomplete_labels() -> None:
    def broken(texts, **kwargs):
        return [{"labels": ["positive"], "scores": [1.0]} for _ in texts]

    with pytest.raises(RuntimeError, match="all three"):
        predict_sentiments(["Text"], classifier=broken)


@pytest.mark.model_smoke
@pytest.mark.skipif(
    os.getenv("RUN_MODEL_SMOKE_TEST") != "1",
    reason="set RUN_MODEL_SMOKE_TEST=1 to load the pinned checkpoint",
)
def test_pinned_model_smoke() -> None:
    classifier = build_classifier(local_files_only=True)
    output = predict_sentiments(
        [
            "The food was wonderful and the service was excellent.",
            "The visit was average and nothing stood out.",
            "The food was awful and the staff were rude.",
        ],
        classifier=classifier,
    )
    assert len(output) == 3
    assert all(row["predicted_sentiment"] in {"positive", "neutral", "negative"} for row in output)
