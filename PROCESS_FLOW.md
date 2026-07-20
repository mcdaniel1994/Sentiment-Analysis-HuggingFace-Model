# Sentiment Analysis Process Flow

The command validates the review dataset before loading the pinned model. It then performs batched inference, calculates comparison metrics, selects a deterministic human-review sample, and publishes the machine-generated artifacts. The client report is completed after the manual sanity check.

```mermaid
flowchart TD
    A["Run CLI<br/>uv run sentiment-analysis"] --> B["Input<br/>data/reviews.csv"]
    B --> C{"Validate dataset"}
    C -->|Invalid| D["Print actionable error<br/>Exit non-zero<br/>Do not leave partial outputs"]
    C -->|Valid| E["Load pinned tokenizer and<br/>BERT Mini MNLI model once"]
    E --> F["Process reviews in batches<br/>Candidate labels:<br/>positive, neutral, negative"]
    F --> G["Normalize predictions<br/>Preserve original row order"]
    G --> H["Map ratings to sentiment<br/>1–2 negative<br/>3 neutral<br/>4–5 positive"]
    H --> I["Calculate metrics<br/>Breakdown, agreement,<br/>confusion matrix, duplicates"]
    I --> J["Select deterministic<br/>20-review manual sample"]
    J --> K["Write artifacts atomically"]

    K --> L["results/predictions.csv<br/>500 enriched reviews"]
    K --> M["results/summary.json<br/>Machine-readable metrics"]
    K --> N["results/manual-review.csv<br/>Human validation sample"]

    L --> O["Manual sanity review"]
    M --> O
    N --> O

    O --> P["reports/sentiment-analysis-report.md<br/>Client-ready findings"]
```

