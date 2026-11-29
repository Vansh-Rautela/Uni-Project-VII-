# NLP baselines

Produced by `make nlp-baselines`. Every number is from a real run.

- Train **991**, validation **217**, test **217**
- Reported on: test (held-out open-class entity vocabulary)
- Data is synthetic and template-generated. These are **upper bounds** on real-world performance; see `nlp/DATASET_CARD.md`.

## Intent classification

| Model | Accuracy | Macro-F1 | Weighted-F1 | Latency |
| --- | ---: | ---: | ---: | ---: |
| Keyword rules | 0.825 | 0.840 | 0.845 | 0.0 ms/ex |
| TF-IDF + LogReg | 0.742 | 0.737 | 0.736 | 0.1 ms/ex |
| LLM few-shot | 0.899 | 0.900 | 0.899 | 1440.7 ms/ex |

### Per-class F1

| Intent | Keyword rules | TF-IDF + LogReg | LLM few-shot | Support |
| --- | ---: | ---: | ---: | ---: |
| `ask_document_question` | 0.789 | 0.577 | 0.759 | 22 |
| `extract_information` | 0.829 | 0.800 | 0.700 | 22 |
| `summarise` | 0.930 | 0.526 | 0.778 | 22 |
| `compare_documents` | 0.977 | 0.842 | 1.000 | 22 |
| `create_task` | 0.743 | 0.545 | 0.952 | 22 |
| `update_task` | 0.703 | 0.792 | 0.913 | 22 |
| `list_tasks` | 0.952 | 0.714 | 0.977 | 22 |
| `set_reminder` | 1.000 | 0.978 | 0.978 | 22 |
| `analyse_tasks` | 1.000 | 0.809 | 1.000 | 22 |
| `chitchat_or_other` | 0.478 | 0.780 | 0.944 | 19 |

### Confusion matrix — LLM few-shot (best macro-F1)

Rows are gold, columns predicted.

```
                       ask_do extrac summar compar create update list_t set_re analys chitch
ask_document_question      22      ·      ·      ·      ·      ·      ·      ·      ·      ·
extract_information         8     14      ·      ·      ·      ·      ·      ·      ·      ·
summarise                   6      2     14      ·      ·      ·      ·      ·      ·      ·
compare_documents           ·      ·      ·     22      ·      ·      ·      ·      ·      ·
create_task                 ·      ·      ·      ·     20      2      ·      ·      ·      ·
update_task                 ·      ·      ·      ·      ·     21      ·      1      ·      ·
list_tasks                  ·      1      ·      ·      ·      ·     21      ·      ·      ·
set_reminder                ·      ·      ·      ·      ·      ·      ·     22      ·      ·
analyse_tasks               ·      ·      ·      ·      ·      ·      ·      ·     22      ·
chitchat_or_other           ·      1      ·      ·      ·      1      ·      ·      ·     17
```

### Most frequent confusions

| Model | Gold | Predicted | Count |
| --- | --- | --- | ---: |
| Keyword rules | `update_task` | `chitchat_or_other` | 9 |
| Keyword rules | `ask_document_question` | `chitchat_or_other` | 7 |
| Keyword rules | `create_task` | `chitchat_or_other` | 6 |
| Keyword rules | `extract_information` | `chitchat_or_other` | 5 |
| TF-IDF + LogReg | `summarise` | `ask_document_question` | 9 |
| TF-IDF + LogReg | `ask_document_question` | `extract_information` | 7 |
| TF-IDF + LogReg | `compare_documents` | `ask_document_question` | 6 |
| TF-IDF + LogReg | `create_task` | `update_task` | 6 |
| LLM few-shot | `extract_information` | `ask_document_question` | 8 |
| LLM few-shot | `summarise` | `ask_document_question` | 6 |
| LLM few-shot | `summarise` | `extract_information` | 2 |
| LLM few-shot | `create_task` | `update_task` | 2 |

## Entity extraction

| Model | Precision | Recall | F1 | Note |
| --- | ---: | ---: | ---: | --- |
| Regex + gazetteer | 0.834 | 0.510 | 0.633 | val F1 0.966 on *seen* values |
| LLM few-shot | 0.877 | 0.647 | 0.745 | 9 predicted strings absent from the utterance |

The gazetteer scores **0.966** on validation (entity values it has seen) and **0.633** on test (values held out of training). That gap is the measurement: without held-out values, entity extraction on this data is a dictionary lookup and a trained tagger would have nothing to improve on.

### Per-tag F1 (test)

| Tag | Regex + gazetteer | LLM few-shot | Support |
| --- | ---: | ---: | ---: |
| `DOCUMENT_REF` | 0.500 | 0.836 | 106 |
| `TASK_REF` | 0.000 | 0.842 | 33 |
| `TASK_TITLE` | 0.000 | 0.723 | 22 |
| `DATE_TIME_EXPR` | 1.000 | 0.744 | 48 |
| `PRIORITY` | 1.000 | 0.690 | 18 |
| `STATUS` | 1.000 | 0.545 | 24 |
| `PERSON` | 0.000 | 0.667 | 17 |
| `REFERENCE_PRONOUN` | 0.720 | 0.308 | 18 |

## Error analysis

### Keyword rules

Accuracy by style: casual 0.808 (21/26), formal 0.935 (43/46), neutral 0.803 (102/127), terse 0.722 (13/18)  
Accuracy by noise: clean 0.853 (145/170), noisy 0.723 (34/47)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| the signing task si finished now. | `update_task` | `chitchat_or_other` | terse | yes |
| ok so summarise what the third file says about liability limits | `summarise` | `chitchat_or_other` | neutral | yes |
| pull the deadline out of the same. | `extract_information` | `chitchat_or_other` | terse | yes |
| Can you mark the vendor chase complete? | `update_task` | `chitchat_or_other` | neutral | no |
| Move the same to two weeks from now. | `update_task` | `chitchat_or_other` | neutral | no |
| Mve this to this Friday. | `update_task` | `chitchat_or_other` | neutral | yes |
| Can you add review the lease as a urgent item for the 14th? | `create_task` | `chitchat_or_other` | neutral | no |
| Does Kavya have any obligations in the amendment? | `ask_document_question` | `chitchat_or_other` | neutral | no |

### TF-IDF + LogReg

Accuracy by style: casual 0.923 (24/26), formal 0.761 (35/46), neutral 0.709 (90/127), terse 0.667 (12/18)  
Accuracy by noise: clean 0.718 (122/170), noisy 0.830 (39/47)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| Is Kavya mentioned in lease.pdf? | `ask_document_question` | `extract_information` | neutral | no |
| Is the managing agent mentioned in service-agreement.docx? | `ask_document_question` | `extract_information` | neutral | no |
| Summarise what the NDA says about liability limits. | `summarise` | `ask_document_question` | neutral | no |
| What are the key points in lease.pdf? | `summarise` | `chitchat_or_other` | neutral | no |
| Is Nikhil mentioned in service-agreement.docx? | `ask_document_question` | `extract_information` | neutral | no |
| Summarise what the invoice says about payment terms. | `summarise` | `ask_document_question` | neutral | no |
| sorry, please contrast the liability limits in the NDA with lease.pdf. | `compare_documents` | `ask_document_question` | formal | no |
| Show the low priority ones. | `list_tasks` | `analyse_tasks` | neutral | no |

### LLM few-shot

Accuracy by style: casual 0.962 (25/26), formal 1.000 (46/46), neutral 0.843 (107/127), terse 0.944 (17/18)  
Accuracy by noise: clean 0.912 (155/170), noisy 0.851 (40/47)

| Utterance | Gold | Predicted | Style | Noisy |
| --- | --- | --- | --- | --- |
| Summarise what the NDA says about liability limits. | `summarise` | `ask_document_question` | neutral | no |
| ok so summarise what the third file says about liability limits | `summarise` | `ask_document_question` | neutral | yes |
| Move them to 5:30pm. | `update_task` | `set_reminder` | neutral | no |
| Put send the signed contract back on the list for the first of next month. | `create_task` | `update_task` | neutral | no |
| Summarise what service-agreement.docx says about notice peridos. | `summarise` | `ask_document_question` | neutral | yes |
| undo that | `chitchat_or_other` | `update_task` | neutral | no |
| When is the delivery window in the NDA | `extract_information` | `ask_document_question` | neutral | yes |
| ok so when is the notice period in the third file? | `extract_information` | `ask_document_question` | neutral | no |

## Test split composition

Styles: {'casual': 26, 'neutral': 127, 'formal': 46, 'terse': 18}  
Noisy: 47 of 217  
Multi-step: 0
