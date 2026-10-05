# Retrieval evaluation

Produced by `make retrieval-eval`. Every number is from a real run against the real embedder and a live pgvector index.

Gold passages are identified by **content**, not chunk id, so this set survives the chunking changes it exists to inform.

## Configurations

| Configuration | Hit@1 | MRR | P@K | R@K | Unsupported-answer rate | Answered when supported | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline K=6 | 0.829 | 0.845 | 0.148 | 0.871 | **1.000** | 1.000 | 30 ms |
| baseline K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 6 ms |
| chunk 160, K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 5 ms |
| chunk 240, K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 5 ms |
| chunk 480, K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 8 ms |
| no overlap, K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 7 ms |
| + hybrid, K=2 | 0.829 | 0.829 | 0.414 | 0.829 | **1.000** | 1.000 | 12 ms |
| + rerank, K=2 | 0.857 | 0.871 | 0.443 | 0.871 | **1.000** | 1.000 | 336 ms |
| + hybrid + rerank, K=2 | 0.857 | 0.871 | 0.443 | 0.871 | **1.000** | 1.000 | 240 ms |
| + judge, K=6 | 0.829 | 0.845 | 0.148 | 0.871 | **0.000** | 0.800 | 2052 ms |
| + hybrid + rerank + judge, K=6 | 0.857 | 0.871 | 0.148 | 0.871 | **0.000** | 0.771 | 2618 ms |

Measured over **35 answerable** and **8 unanswerable** questions.

**Hit@1** is the share of answerable questions whose gold passage was ranked first, and **MRR** averages the reciprocal of that rank. Both are reported because **P@K is bounded here**: most questions have one gold passage, so with K=6 the highest achievable precision is 0.167 and the number says more about K than about the system.

**Unsupported-answer rate** is the share of unanswerable questions the system answered anyway, and it is the number that matters most. The unanswerable questions are deliberately *on-topic*: each names a document in the corpus and asks about something that document does not contain, so both lexical and semantic similarity are high. Off-topic questions are easy to reject and a system evaluated only on those looks far safer than it is.

**Answered when supported** is the other side of the same coin: a system that declines everything scores 0.000 on unsupported answers and is useless. Both columns have to be read together.

## Failures worth reading

Per-question detail for **+ judge, K=6**:

| Question | Class | R | Top similarity | Answered | Signals |
| --- | --- | ---: | ---: | --- | --- |
| When is the compliance report due? | answerable | 0.00 | 0.804 | yes | above_similarity_floor, judge_sufficient |
| How far in advance must the tenant give notice to renew? | answerable | 0.00 | 0.826 | yes | above_similarity_floor, judge_sufficient |
| How quickly must a suspected breach be reported? | answerable | 0.00 | 0.804 | yes | above_similarity_floor, judge_sufficient |
| What happens if I lose my access card? | answerable | 0.00 | 0.675 | yes | above_similarity_floor, judge_sufficient |
| What notice periods appear across these documents? | answerable | 0.50 | 0.679 | no | above_similarity_floor, judge_insufficient |
