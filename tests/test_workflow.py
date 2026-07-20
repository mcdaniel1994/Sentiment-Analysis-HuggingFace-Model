import csv
import json
from pathlib import Path

import pytest

from sentiment_analysis.workflow import run_analysis


class WorkflowClassifier:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def __call__(self, texts, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("inference failed")
        return [
            {
                "labels": ["positive", "neutral", "negative"],
                "scores": [0.6, 0.3, 0.1],
            }
            for _ in texts
        ]


def make_input(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["review_id", "rating", "review_text"])
        writer.writeheader()
        for rating in range(1, 6):
            for index in range(4):
                writer.writerow(
                    {
                        "review_id": rating * 10 + index,
                        "rating": rating,
                        "review_text": f"Review {rating}-{index}",
                    }
                )


def test_workflow_writes_complete_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    predictions = tmp_path / "results" / "predictions.csv"
    summary_path = tmp_path / "results" / "summary.json"
    manual = tmp_path / "results" / "manual.csv"
    make_input(source)
    classifier = WorkflowClassifier()

    summary = run_analysis(
        input_path=source,
        predictions_path=predictions,
        summary_path=summary_path,
        manual_review_path=manual,
        batch_size=6,
        classifier=classifier,
    )

    assert classifier.calls == 4
    assert summary["review_count"] == 20
    assert json.loads(summary_path.read_text())["review_count"] == 20
    with predictions.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 20
    with manual.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 20


def test_workflow_failure_does_not_publish_outputs(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    make_input(source)
    outputs = [tmp_path / name for name in ("predictions.csv", "summary.json", "manual.csv")]

    with pytest.raises(RuntimeError, match="inference failed"):
        run_analysis(
            input_path=source,
            predictions_path=outputs[0],
            summary_path=outputs[1],
            manual_review_path=outputs[2],
            classifier=WorkflowClassifier(fail=True),
        )

    assert not any(path.exists() for path in outputs)

