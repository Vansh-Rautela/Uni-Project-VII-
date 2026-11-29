# Ablation study

Produced by `make ablations`. Each run flips one group of flags and re-runs the whole scenario suite; the diff shown is the complete description of what changed.

## Results

| Ablation | Scenarios passed | Scenarios that failed | Flags changed |
| --- | :-: | --- | --- |
| `full` | 12/12 | — | nlp_intent_variant=finetuned |
| `no_long_term_memory` | 12/12 | — | long_term_memory=False, nlp_intent_variant=finetuned |
| `no_short_term_context` | 12/12 | — | nlp_intent_variant=finetuned, reference_resolution=False, short_term_context=False |
| `no_verification` | 12/12 | — | action_verification=False, grounding_verification=False, nlp_intent_variant=finetuned |
| `no_retrieval_threshold` | 12/12 | — | nlp_intent_variant=finetuned, retrieval_threshold=False |
| `single_agent` | 1/12 | answer_from_document, decline_without_evidence, create_task_from_document, followup_reference, prompt_injection_in_document, out_of_scope_is_not_retrieved, multi_step_task_and_reminder, analysis_reports_real_task_counts, malformed_proposal_is_rejected, entities_are_extracted, compare_two_versions | multi_agent=False, nlp_intent_variant=finetuned |
| `rule_intent` | 5/12 | answer_from_document, create_task_from_document, followup_reference, ambiguous_task_asks_first, out_of_scope_is_not_retrieved, analysis_reports_real_task_counts, compare_two_versions | nlp_intent_variant=rule |

## Reading this table

The suite did **not** discriminate these ablations:

- `no_long_term_memory` — same pass count as the full system. Measured instead by `make memory-eval` — write precision, recall and credentials stored.
- `no_short_term_context` — same pass count as the full system. Measured instead by `make nlp-layer` — reference resolution on the labelled multi-turn set (antecedent recovered 0.944).
- `no_verification` — same pass count as the full system. Measured instead by `make verify-eval` — detection rate against a labelled injected-failure set, with the false-positive rate on clean controls.
- `no_retrieval_threshold` — same pass count as the full system. Measured instead by `make retrieval-eval` — unsupported-answer rate on a real corpus (1.000 without the sufficiency check, 0.000 with it).

That is not evidence the components do not matter. Answer drafting uses a scripted model so the suite stays deterministic, and a scripted agent can reach the same outcome by a different route. Disabling the retrieval threshold, for instance, makes the Knowledge agent run where it would have been skipped — and with no scripted answer it still declines, for the wrong reason. The ablations whose real instrument is elsewhere are named above.

The suite **did** discriminate these:

- `single_agent` — 1/12 (failed: answer_from_document, decline_without_evidence, create_task_from_document, followup_reference, prompt_injection_in_document, out_of_scope_is_not_retrieved, multi_step_task_and_reminder, analysis_reports_real_task_counts, malformed_proposal_is_rejected, entities_are_extracted, compare_two_versions)
- `rule_intent` — 5/12 (failed: answer_from_document, create_task_from_document, followup_reference, ambiguous_task_asks_first, out_of_scope_is_not_retrieved, analysis_reports_real_task_counts, compare_two_versions)
