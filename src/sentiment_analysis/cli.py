"""Command-line interface for the sentiment workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from sentiment_analysis.config import (
    BATCH_SIZE,
    DEFAULT_INPUT,
    DEFAULT_MANUAL_REVIEW,
    DEFAULT_PREDICTIONS,
    DEFAULT_SUMMARY,
)
from sentiment_analysis.data_io import DataValidationError
from sentiment_analysis.workflow import run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify written reviews and compare sentiment with star ratings."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--manual-review", type=Path, default=DEFAULT_MANUAL_REVIEW)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run_analysis(
            input_path=args.input,
            predictions_path=args.predictions,
            summary_path=args.summary,
            manual_review_path=args.manual_review,
            batch_size=args.batch_size,
        )
    except (DataValidationError, OSError, RuntimeError, ValueError) as exc:
        print(f"sentiment-analysis: error: {exc}", file=sys.stderr)
        return 1

    model = summary["model_sentiment"]
    print(f"Analyzed {summary['review_count']} reviews (mean rating {summary['mean_rating']:.2f}).")
    print(
        "Model sentiment: "
        + ", ".join(
            f"{label}={values['count']} ({values['percentage']:.2f}%)"
            for label, values in model.items()
        )
    )
    print(f"Rating/model agreement: {summary['agreement']['percentage']:.2f}%")
    return 0

