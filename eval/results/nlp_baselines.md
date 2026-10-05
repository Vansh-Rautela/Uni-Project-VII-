# NLP baselines

Produced by `make nlp-baselines`. Every number is from a real run.

- Train **991**, validation **217**, test **217**
- Reported on: test (held-out open-class entity vocabulary)
- Data is synthetic and template-generated. These are **upper bounds** on real-world performance; see `nlp/DATASET_CARD.md`.

## Intent classification

| Model | Accuracy | Macro-F1 | Weighted-F1 | Latency |
| --- | ---: | ---: | ---: | ---: |
| Keyword rules | 0.701 | 0.732 | 0.737 | 0.0 ms/ex |
| TF-IDF + LogReg | 0.719 | 0.718 | 0.718 | 0.1 ms/ex |
| LLM few-shot | 0.903 | 0.904 | 0.904 | 1399.8 ms/ex |

### Per-class F1

| Intent | Keyword rules | TF-IDF + LogReg | LLM few-shot | Support |
| --- | ---: | ---: | ---: | ---: |
| `ask_document_question` | 0.647 | 0.552 | 0.772 | 22 |
| `extract_information` | 0.703 | 0.830 | 0.930 | 22 |
| `summarise` | 0.905 | 0.540 | 0.757 | 22 |
| `compare_documents` | 0.952 | 0.778 | 1.000 | 22 |
| `create_task` | 0.429 | 0.606 | 0.955 | 22 |
| `update_task` | 0.650 | 0.667 | 0.952 | 22 |
| `list_tasks` | 0.842 | 0.720 | 0.829 | 22 |
| `set_reminder` | 0.927 | 0.913 | 1.000 | 22 |
| `analyse_tasks` | 0.900 | 0.842 | 0.978 | 22 |
| `chitchat_or_other` | 0.370 | 0.732 | 0.865 | 19 |

### Confusion matrix — LLM few-shot (best macro-F1)

Rows are gold, columns predicted.

```
                       ask_do extrac summar compar create update list_t set_re analys chitch
ask_document_question      22      ·      ·      ·      ·      ·      ·      ·      ·      ·
extract_information         2     20      ·      ·      ·      ·      ·      ·      ·      ·
summarise                   7      1     14      ·      ·      ·      ·      ·      ·      ·
compare_documents           ·      ·      ·     22      ·      ·      ·      ·      ·      ·
create_task                 ·      ·      ·      ·     21      ·      1      ·      ·      ·
update_task                 ·      ·      ·      ·      ·     20      1      ·      1      ·
list_tasks                  3      ·      ·      ·      ·      ·     17      ·      ·      2
set_reminder                ·      ·      ·      ·      ·      ·      ·     22      ·      ·
analyse_tasks               ·      ·      ·      ·      ·      ·      ·      ·     22      ·
chitchat_or_other           1      ·      1      ·      1      ·      ·      ·      ·     16
```

### Most frequent confusions

| Model | Gold | Predicted | Count |
| --- | --- | --- | ---: |
| Keyword rules | `ask_document_question` | `chitchat_or_other` | 10 |
| Keyword rules | `create_task` | `chitchat_or_other` | 10 |
| Keyword rules | `extract_information` | `chitchat_or_other` | 9 |
| Keyword rules | `update_task` | `chitchat_or_other` | 9 |
| TF-IDF + LogReg | `summarise` | `ask_document_question` | 12 |
| TF-IDF + LogReg | `compare_documents` | `ask_document_question` | 8 |
| TF-IDF + LogReg | `ask_document_question` | `extract_information` | 6 |
| TF-IDF + LogReg | `create_task` | `update_task` | 6 |
| LLM few-shot | `summarise` | `ask_document_question` | 7 |
| LLM few-shot | `list_tasks` | `ask_document_question` | 3 |
| LLM few-shot | `extract_information` | `ask_document_question` | 2 |
| LLM few-shot | `list_tasks` | `chitchat_or_other` | 2 |

## Entity extraction

| Model | Precision | Recall | F1 | Note |
| --- | ---: | ---: | ---: | --- |
| Regex + gazetteer | 0.710 | 0.502 | 0.588 | val F1 0.976 on *seen* values |
| LLM few-shot | 0.782 | 0.558 | 0.651 | 10 predicted strings absent from the utterance |

The gazetteer scores **0.976** on validation (entity values it has seen) and **0.588** on test (values held out of training). That gap is the measurement: without held-out values, entity extraction on this data is a dictionary lookup and a trained tagger would have nothing to improve on.

### Per-tag F1 (test)

| Tag | Regex + gazetteer | LLM few-shot | Support |
| --- | ---: | ---: | ---: |
| `DOCUMENT_REF` | 0.419 | 0.694 | 102 |
| `TASK_REF` | 0.000 | 0.273 | 33 |
| `TASK_TITLE` | 0.000 | 0.737 | 22 |
| `DATE_TIME_EXPR` | 1.000 | 0.875 | 44 |
| `PRIORITY` | 1.000 | 0.844 | 26 |
| `STATUS` | 1.000 | 0.789 | 20 |
| `PERSON` | 0.000 | 0.118 | 11 |
| `REFERENCE_PRONOUN` | 0.781 | 0.340 | 25 |

## Error analysis

### Keyword rules

Accuracy by style: casual 0.667 (18/27), formal 0.820 (41/50), neutral 0.703 (78/111), terse 0.517 (15/29)  
Accuracy by noise: clean 0.738 (118/160), noisy 0.596 (34/57)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| hey, can you add read the new policy document as a medium priority item for three days from now | `create_task` | `chitchat_or_other` | neutral | yes |
| ove the same to this Friday. | `update_task` | `chitchat_or_other` | neutral | yes |
| Can you mark the landlord follow-up overdue? | `update_task` | `chitchat_or_other` | neutral | no |
| Can you add renew the insurance policy as a high priority item for 9am? | `create_task` | `chitchat_or_other` | neutral | no |
| Please create a task to read the new policy document and mark it medium priority. | `create_task` | `update_task` | formal | no |
| Please create a task to renew the insurance policy and mark it low priority. | `create_task` | `update_task` | formal | no |
| whats in the vendor notice about liability limits | `ask_document_question` | `chitchat_or_other` | casual | no |
| whats in the policy document about notice periods | `ask_document_question` | `chitchat_or_other` | casual | yes |

### TF-IDF + LogReg

Accuracy by style: casual 0.852 (23/27), formal 0.620 (31/50), neutral 0.757 (84/111), terse 0.621 (18/29)  
Accuracy by noise: clean 0.725 (116/160), noisy 0.702 (40/57)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| Please contrast the liability limits in the contract with the policy document. | `compare_documents` | `ask_document_question` | formal | no |
| hey, can you add read the new policy document as a medium priority item for three days from now | `create_task` | `update_task` | neutral | yes |
| Please create a task to read the new policy document and mark it medium priority. | `create_task` | `update_task` | formal | no |
| Please create a task to renew the insurance policy and mark it low priority. | `create_task` | `update_task` | formal | no |
| sorry, please contrast the delivery obligations in the vendor notice with lease.pdf. | `compare_documents` | `ask_document_question` | formal | yes |
| what should I invest in? | `chitchat_or_other` | `extract_information` | neutral | no |
| Who is responsible for payment terms under lease.pdf | `ask_document_question` | `extract_information` | formal | yes |
| quick one -- what are the key points in the policy document? | `summarise` | `ask_document_question` | neutral | no |

### LLM few-shot

Accuracy by style: casual 0.963 (26/27), formal 1.000 (50/50), neutral 0.883 (98/111), terse 0.759 (22/29)  
Accuracy by noise: clean 0.925 (148/160), noisy 0.842 (48/57)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| Show me it. | `list_tasks` | `ask_document_question` | terse | no |
| Summarise what lease.pdf says about liability limits. | `summarise` | `ask_document_question` | neutral | no |
| i need you to show me that. | `list_tasks` | `ask_document_question` | terse | no |
| when is the termination clause in the vendor notice? | `extract_information` | `ask_document_question` | neutral | yes |
| draft a resignation letter | `chitchat_or_other` | `create_task` | casual | no |
| the landlord follow-up is still open nwo. | `update_task` | `list_tasks` | terse | yes |
| the one I added yesterday is still open now. | `update_task` | `analyse_tasks` | terse | no |
| is my data private | `chitchat_or_other` | `ask_document_question` | neutral | yes |

## Test split composition

Styles: {'formal': 50, 'neutral': 111, 'terse': 29, 'casual': 27}  
Noisy: 57 of 217  
Multi-step: 0
