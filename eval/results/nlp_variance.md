# Seed variance

Produced by `make nlp-variance`. Every number is from a real run.

The dataset was regenerated under **5 seeds**. Each seed draws a different held-out template set and a different held-out entity vocabulary, so the spread below is the variance a single-seed comparison hides.

## Intent macro-F1 across seeds

| Model | Mean | Min | Max | Spread | Std dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword rules | **0.806** | 0.745 | 0.887 | 0.141 | 0.059 |
| TF-IDF + LogReg | **0.723** | 0.639 | 0.769 | 0.130 | 0.054 |
| Fine-tuned DistilBERT | **0.848** | 0.801 | 0.887 | 0.086 | 0.034 |

## Per seed

| Seed | Keyword rules | TF-IDF + LogReg | Fine-tuned DistilBERT |
| ---: | ---: | ---: | ---: |
| 20251005 | 0.840 | 0.736 | 0.838 |
| 7 | 0.802 | 0.769 | 0.838 |
| 1337 | 0.756 | 0.704 | 0.801 |
| 42 | 0.887 | 0.769 | 0.874 |
| 2718 | 0.745 | 0.639 | 0.887 |

## Paired comparison

Comparing means across seeds throws away the pairing: each seed produces *one* dataset that every model is scored on, so the per-seed difference is the statistic with the least noise in it.

| Against | Mean delta | Seeds won | Worst case | Best case |
| --- | ---: | ---: | ---: | ---: |
| Keyword rules | **+0.042** | 3/5 | -0.013 | +0.142 |
| TF-IDF + LogReg | **+0.124** | 5/5 | +0.070 | +0.248 |

## What this means

- Fine-tuning beats the keyword baseline on **3 of 5 seeds**, by +0.042 macro-F1 on average.
- Per-seed deltas range from -0.013 to +0.142.
- The largest single-model spread across seeds is **0.141**.

**This does not establish that fine-tuning beats keyword rules on this dataset.** It loses on 2 of 5 seeds, and the spread within a single model is larger than the gap between the two. A single-seed comparison would have reported whichever model that seed happened to favour.

What the data *does* support: fine-tuning is the more **stable** of the two (std dev 0.034 against 0.059), and it beats TF-IDF consistently. The keyword baseline is also not a free lunch -- it is 100+ lines of hand-written patterns tuned to this exact taxonomy, which is why it does well on a synthetic dataset built from templates and why it would be expected to degrade fastest on real user phrasing.

The cause is test-set size: 217 examples drawn from 38 held-out templates. Which templates land in the test split moves a rule-based baseline by more than most modelling choices do. A larger template pool would narrow this, and is the honest next step for anyone extending the work.
