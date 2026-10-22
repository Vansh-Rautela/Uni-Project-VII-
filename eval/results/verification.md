# Verification stage

Produced by `make verify-eval`. Every number is from a real run of the checkers in `backend/app/verification/checks.py`.

## Summary

- Planted defects: **7**
- Detected: **7** (**1.000** detection rate)
- Clean controls: **4**, false positives: **0** (0.000)

Both numbers have to be read together. A checker that rejected every request would detect every defect and be useless.

## Detection by check

| Check | Detected | Planted |
| --- | ---: | ---: |
| action | 4 | 4 |
| citation | 1 | 1 |
| claim | 2 | 2 |

## Cases

| Case | Planted defect | Detected | Correct |
| --- | :-: | :-: | :-: |
| action: row matches the claim | no | no | ok |
| action: claimed row was never written | yes | yes | ok |
| action: stored field differs from the claim | yes | yes | ok |
| action: update claimed a status it did not set | yes | yes | ok |
| action: reminder is attached to its task | no | no | ok |
| action: reminder was never attached | yes | yes | ok |
| citation: points at a retrieved passage | no | no | ok |
| citation: fabricated, never retrieved | yes | yes | ok |
| claim: restates the passage | no | no | ok |
| claim: invented, no basis in the text | yes | yes | ok |
| claim: one sound sentence, one invented | yes | yes | ok |
| claim: negates the passage (lexical checker cannot see this) | yes | no | known miss |

## Known limitation

The claim checker is lexical: it measures how much of a sentence's content appears in the passages cited. That catches **invention** -- a sentence with no basis in the retrieved text -- and cannot catch **contradiction**, because a sentence that negates a passage shares nearly all of its words. The negation case above is reported as a known miss rather than counted as a failure, and settling entailment needs an NLI model. The action read-back has no such limit: it compares a claim against the stored row.
