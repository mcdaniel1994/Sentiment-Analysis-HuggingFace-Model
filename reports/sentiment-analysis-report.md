# Harbor House Café Review Sentiment Report

## Executive conclusion

The 4.5-star average is supported by the rating distribution: 432 of 500 reviews (86.4%) are four or five stars. However, the selected BERT Mini model does **not** provide a trustworthy independent sentiment breakdown for these reviews.

The model divided the reviews evenly between positive and neutral sentiment and identified no negative reviews at all. Its labels agreed with the rating-derived sentiment bands on only 262 reviews (52.4%). A human check of 20 deliberately challenging predictions found 9 correct, 10 incorrect, and 1 questionable result. The output scores were also tightly clustered, indicating that the model rarely separated one sentiment label clearly from the others.

The practical conclusion is that the star average itself looks internally consistent, but this model's 50/50 sentiment split should not be presented to the client as a reliable measurement of the written reviews.

## Reviews analyzed

- Total reviews: **500**
- Average rating: **4.50 out of 5**
- Unique review texts: **493**
- Duplicate rows beyond the first occurrence: **7**

For comparison, ratings were grouped as follows: one or two stars are negative, three stars are neutral, and four or five stars are positive.

| Sentiment | Rating-derived count | Rating-derived share | Model count | Model share |
|---|---:|---:|---:|---:|
| Positive | 432 | 86.4% | 250 | 50.0% |
| Neutral | 38 | 7.6% | 250 | 50.0% |
| Negative | 30 | 6.0% | 0 | 0.0% |

The model therefore understated positive sentiment by 182 reviews and failed to detect any negative sentiment, even though the dataset contains 30 one- or two-star reviews.

## Where the labels disagreed

The overall rating/model agreement was **52.4%**. The table below treats the rating band as the row and the model prediction as the column.

| Rating-derived sentiment | Model negative | Model neutral | Model positive | Row total |
|---|---:|---:|---:|---:|
| Negative | 0 | 16 | 14 | 30 |
| Neutral | 0 | 32 | 6 | 38 |
| Positive | 0 | 202 | 230 | 432 |

All 30 rating-negative reviews were missed. Among rating-positive reviews, 202 were classified as neutral. Disagreements occurred on 12 one-star, 18 two-star, 6 three-star, 54 four-star, and 148 five-star reviews.

## Manual sanity check

The manual review used four examples from every star rating. For each rating, it included the two lowest-scoring predictions and two systematically distributed examples. This makes the sample useful for finding failure modes, but it is intentionally not a representative random sample from which to estimate a population-wide accuracy rate.

| Assessment | Count |
|---|---:|
| Correct | 9 |
| Questionable | 1 |
| Incorrect | 10 |

Specific examples explain the central problems:

- Review 47 complains about small portions, an order being wrong twice, and an unwillingness to recommend the café. The model labeled it positive; the human assessment is negative.
- Review 439 calls the café a great spot, praises the staff, and says “Five stars without hesitation.” The model labeled it neutral; the human assessment is positive.
- Review 192 is a genuine rating/text discrepancy. Its two-star rating maps to negative, but its words—“decent,” “fine,” and “nothing memorable”—read as neutral. The model's neutral label is reasonable here.
- Review 156 combines perfectly brewed coffee with annoyed staff and concludes that the café is fine for a quick stop. The neutral model label reasonably captures this mixed text even though its four-star rating maps to positive.

The complete judgments and notes are available in `results/manual-review.csv`.

## Why the discrepancy is happening

The model is a compact BERT model trained for natural-language inference, not directly for restaurant sentiment. This project uses it in zero-shot mode because the originally named base checkpoint does not contain a trained sentiment head. That approach can rank sentiment labels, but it is weaker than a model trained specifically on sentiment examples.

The score diagnostics reinforce that limitation:

- Mean top score: **0.3601**
- Median top score: **0.3561**
- Predictions with a top score below 0.4: **491 of 500**
- Mean gap between the top two labels: **0.0233**

With three labels, a near-even result would be approximately 0.333 per label. These scores are relative rankings rather than calibrated probabilities, but their narrow margins show that small score differences determined many final labels.

The dataset also uses a limited set of repeated sentence patterns and contains mixed reviews that praise one aspect while criticizing another. Those characteristics make fine-grained distinctions between neutral and positive especially difficult for this small zero-shot model.

## Recommendation

Use the rating distribution—not the model's 50/50 split—as the primary evidence for the current client report. Include selected written examples to explain the small set of mixed or mismatched cases.

If an independent automated sentiment percentage is required for a future client deliverable, rerun the analysis with an approved model that was trained specifically for three-way sentiment classification and validate it against a larger human-labeled sample before publishing its totals.

## Method and limitations

All 500 reviews were processed once with `prajjwal1/bert-mini-mnli` pinned to revision `2793a188a2d6f995f9e6a5f73d9dd8b7a3a3aaa6`. Candidate labels were negative, neutral, and positive, using the fixed hypothesis “This review expresses [label] sentiment.” No training or fine-tuning was performed.

The analysis is reproducible, but the model output is model-assisted evidence rather than ground truth. The review language appears templated, seven rows duplicate other review texts, the manual sample emphasizes uncertain cases, and the zero-shot scores are not calibrated probabilities. No causal conclusions should be drawn from the relationship between written language and star ratings.
