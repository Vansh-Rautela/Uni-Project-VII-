# Fine-tuned NLP models vs. baselines

Produced by `make train-nlp`. Every number is from a real run on the frozen test split, which uses templates and open-class entity values neither model saw in training.

Data is synthetic and template-generated; these are upper bounds on real-world performance. See `nlp/DATASET_CARD.md`.

## Intent classification

| Model | Accuracy | Macro-F1 | Latency |
| --- | ---: | ---: | ---: |
| Keyword rules | 0.825 | 0.840 | ~0 ms |
| TF-IDF + LogReg | 0.742 | 0.737 | 0.1 ms |
| **Fine-tuned DistilBERT** | 0.843 | 0.838 | ~8 ms |

Against the best baseline (Keyword rules, macro-F1 0.840), fine-tuning is **-0.002** macro-F1 at roughly 1/175th the latency of the LLM.

### Per-class F1

| Intent | TF-IDF | LLM few-shot | Fine-tuned | Support |
| --- | ---: | ---: | ---: | ---: |
| `ask_document_question` | 0.577 | nan | 0.500 | 22 |
| `extract_information` | 0.800 | nan | 0.746 | 22 |
| `summarise` | 0.526 | nan | 0.837 | 22 |
| `compare_documents` | 0.842 | nan | 1.000 | 22 |
| `create_task` | 0.545 | nan | 0.957 | 22 |
| `update_task` | 0.792 | nan | 0.850 | 22 |
| `list_tasks` | 0.714 | nan | 0.792 | 22 |
| `set_reminder` | 0.978 | nan | 0.977 | 22 |
| `analyse_tasks` | 0.809 | nan | 0.842 | 22 |
| `chitchat_or_other` | 0.780 | nan | 0.878 | 19 |

## Entity extraction

| Model | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Regex + gazetteer | 0.834 | 0.510 | 0.633 |
| **Fine-tuned DistilBERT** | 0.749 | 0.825 | 0.785 |

### Per-tag F1

| Tag | Gazetteer | LLM few-shot | Fine-tuned | Support |
| --- | ---: | ---: | ---: | ---: |
| `DOCUMENT_REF` | 0.500 | nan | 0.803 | 106 |
| `TASK_REF` | 0.000 | nan | 0.651 | 33 |
| `TASK_TITLE` | 0.000 | nan | 0.524 | 22 |
| `DATE_TIME_EXPR` | 1.000 | nan | 0.958 | 48 |
| `PRIORITY` | 1.000 | nan | 0.900 | 18 |
| `STATUS` | 1.000 | nan | 0.889 | 24 |
| `PERSON` | 0.000 | nan | 0.500 | 17 |
| `REFERENCE_PRONOUN` | 0.720 | nan | 0.762 | 18 |

## Generalisation gap

| Model | Validation | Test | Gap |
| --- | ---: | ---: | ---: |
| Intent, fine-tuned (macro-F1) | 0.996 | 0.838 | -0.158 |
| Entities, fine-tuned (F1) | 0.995 | 0.785 | -0.210 |

Validation uses templates and entity values from the training distribution; test uses neither. Both models score near-perfectly on validation, so the test figure is the only one that says anything about unseen input.
