"""Validated CSV input and atomic artifact output."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from sentiment_analysis.config import REQUIRED_COLUMNS


class DataValidationError(ValueError):
    """Raised when an input dataset violates the public data contract."""


def load_reviews(path: Path) -> list[dict[str, Any]]:
    """Load and validate review rows while preserving file order."""
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise DataValidationError(f"input file does not exist: {path}") from exc

    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataValidationError("input CSV is missing a header row")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise DataValidationError(
                "input CSV is missing required column(s): " + ", ".join(missing)
            )

        reviews: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for line_number, source in enumerate(reader, start=2):
            review_id = (source.get("review_id") or "").strip()
            text = (source.get("review_text") or "").strip()
            raw_rating = (source.get("rating") or "").strip()

            if not review_id:
                raise DataValidationError(f"line {line_number}: review_id is blank")
            if review_id in seen_ids:
                raise DataValidationError(
                    f"line {line_number}: duplicate review_id {review_id!r}"
                )
            if not text:
                raise DataValidationError(f"line {line_number}: review_text is blank")
            try:
                rating = int(raw_rating)
            except ValueError as exc:
                raise DataValidationError(
                    f"line {line_number}: rating must be an integer; received {raw_rating!r}"
                ) from exc
            if rating not in range(1, 6):
                raise DataValidationError(
                    f"line {line_number}: rating must be between 1 and 5; received {rating}"
                )

            seen_ids.add(review_id)
            reviews.append(
                {"review_id": review_id, "rating": rating, "review_text": text}
            )

    if not reviews:
        raise DataValidationError("input CSV contains no review rows")
    return reviews


def load_manual_annotations(path: Path) -> dict[str, dict[str, str]]:
    """Read existing human annotations so reruns do not erase completed work."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"review_id", "human_sentiment", "assessment", "notes"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            return {}
        return {
            row["review_id"]: {
                "human_sentiment": row.get("human_sentiment", ""),
                "assessment": row.get("assessment", ""),
                "notes": row.get("notes", ""),
            }
            for row in reader
        }


def write_artifacts_atomically(
    csv_outputs: Sequence[tuple[Path, Sequence[Mapping[str, Any]], Sequence[str]]],
    json_outputs: Sequence[tuple[Path, Mapping[str, Any]]],
) -> None:
    """Stage every artifact before replacing any requested final path."""
    staged: list[tuple[Path, Path]] = []
    try:
        for path, rows, columns in csv_outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = _temporary_sibling(path)
            with temp_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            staged.append((temp_path, path))

        for path, payload in json_outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = _temporary_sibling(path)
            with temp_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            staged.append((temp_path, path))

        for temp_path, final_path in staged:
            os.replace(temp_path, final_path)
    finally:
        for temp_path, _ in staged:
            temp_path.unlink(missing_ok=True)


def _temporary_sibling(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    return Path(name)

