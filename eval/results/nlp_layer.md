# NLP layer: references, temporal, ambiguity

Produced by `make nlp-layer`. Every number is from a real run.
Reference time for temporal normalisation: `2026-10-05T14:30:00+05:30`.

## Reference resolution

| Resolver | Antecedent recovered | Exact match | No residual reference | Latency |
| --- | ---: | ---: | ---: | ---: |
| rule | 0.944 | 0.444 | 0.944 | 0.0 ms |

**Antecedent recovered** is the metric that matters downstream: retrieval needs the right entity in the query, not the exact gold phrasing. **Exact match** is stricter than the system requires and is reported because it is the number a reader would otherwise assume.

By reference kind:

- `rule`: definite_description 1/1, ellipsis 13/14, pronoun 20/21

## Temporal normalisation

- Expressions in the test split: **48**
- Resolved to an absolute timestamp: **48** (100.0%)
- Cost: **2875 microseconds** per expression

This measures coverage, not correctness: exact timestamps are asserted by the table-driven tests in `backend/tests/test_temporal.py`, which pin 51 cases against a fixed reference time. Nothing here is computed by a model.

## Ambiguity detection

| Metric | Value |
| --- | ---: |
| Threshold | 0.50 |
| Precision | **1.000** |
| Recall | **0.850** |
| F1 | 0.919 |
| Accuracy | 0.923 |

Confusion: {'tp': 17, 'fp': 0, 'tn': 19, 'fn': 3} over 39 test rows.

### Threshold sweep (validation split)

| Threshold | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0.25 | 0.944 | 0.895 | 0.919 |
| 0.30 | 0.944 | 0.895 | 0.919 |
| 0.40 | 0.944 | 0.895 | 0.919 |
| 0.50 | 0.944 | 0.895 | 0.919 |
| 0.55 | 0.944 | 0.895 | 0.919 |
| 0.60 | 1.000 | 0.368 | 0.538 |
| 0.70 | 1.000 | 0.368 | 0.538 |
| 0.85 | 1.000 | 0.368 | 0.538 |

Tuned on validation only; the test split above is scored at the configured threshold, not at the sweep's best.

### Where it is wrong

| Utterance | Error |
| --- | --- |
| What's in there about the penalty for late payment? | false negative |
| What's in there about the notice period? | false negative |
| What's in there about the governing law? | false negative |
