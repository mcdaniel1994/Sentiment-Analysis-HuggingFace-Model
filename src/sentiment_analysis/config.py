"""Immutable project configuration."""

from pathlib import Path

MODEL_ID = "prajjwal1/bert-mini-mnli"
MODEL_REVISION = "2793a188a2d6f995f9e6a5f73d9dd8b7a3a3aaa6"
MODEL_TASK = "zero-shot-classification"
SENTIMENT_LABELS = ("negative", "neutral", "positive")
HYPOTHESIS_TEMPLATE = "This review expresses {} sentiment."
BATCH_SIZE = 16

# The checkpoint has generic LABEL_n metadata. A direct NLI probe confirms the
# original GLUE training order below. Name it explicitly instead of relying on
# the zero-shot pipeline's implicit final-logit fallback.
NLI_ID_TO_LABEL = {0: "contradiction", 1: "entailment", 2: "neutral"}
NLI_LABEL_TO_ID = {label: index for index, label in NLI_ID_TO_LABEL.items()}

DEFAULT_INPUT = Path("data/reviews.csv")
DEFAULT_PREDICTIONS = Path("results/predictions.csv")
DEFAULT_SUMMARY = Path("results/summary.json")
DEFAULT_MANUAL_REVIEW = Path("results/manual-review.csv")

REQUIRED_COLUMNS = ("review_id", "rating", "review_text")
PREDICTION_COLUMNS = (
    *REQUIRED_COLUMNS,
    "rating_sentiment",
    "predicted_sentiment",
    "negative_score",
    "neutral_score",
    "positive_score",
    "prediction_score",
    "rating_model_agreement",
)
MANUAL_REVIEW_COLUMNS = (
    *PREDICTION_COLUMNS,
    "human_sentiment",
    "assessment",
    "notes",
)


def rating_to_sentiment(rating: int) -> str:
    """Map a 1–5 star rating to the project's three sentiment bands."""
    if rating in (1, 2):
        return "negative"
    if rating == 3:
        return "neutral"
    if rating in (4, 5):
        return "positive"
    raise ValueError(f"rating must be between 1 and 5; received {rating}")
