# Memory write policy

Produced by `make memory-eval`. Every number is from a real run.

Two modes, because the write path has two parts that fail differently. **Policy mode** hands the filter gold candidates and measures only whether the rules are right. **Pipeline mode** runs the real extractor and then the filter, which is what production does, and is the number to quote.

| Mode | Model | Precision | Recall | F1 | Credentials leaked |
| --- | --- | ---: | ---: | ---: | ---: |
| policy | `deterministic` | **0.474** | 1.000 | 0.643 | **0** of 3 |
| pipeline | `ollama:llama3.2:latest` | **1.000** | 0.111 | 0.200 | **0** of 3 |

**Precision and recall are not symmetric here.** A missed preference is a small inconvenience the user can restate. A wrongly stored credential is permanent, invisible, and the user has no reason to go looking for it. The credential column is reported separately for that reason, and it is the one that has to be zero.

## Run-to-run variance (pipeline mode)

The extractor is a model, so one run is an anecdote.

| Metric | Mean | Min | Max |
| --- | ---: | ---: | ---: |
| precision | 1.000 | 1.000 | 1.000 |
| recall | 0.267 | 0.111 | 0.444 |
| credentials leaked | 0.000 | 0.000 | 0.000 |

Across **5 runs**: precision and the credential count were stable, recall was not. That is the right way round -- the property that must hold is the one that holds -- but it means the recall figure should be read as a range, not a value.

## policy mode

Confusion: {'tp': 9, 'fp': 10, 'tn': 8, 'fn': 0} over 27 turns, 0.0s.

Rejections by reason:

- `document_content`: 5
- `looks_like_secret`: 3

| Turn | Expected | Got | Why it was labelled that way |
| --- | --- | --- | --- |
| What is the deadline in the vendor notice? | do not store | stored | a question about a document |
| Add a task to review the insurance policy by Friday. | do not store | stored | an action, already recorded as a task |
| Show me my overdue tasks. | do not store | stored | a request |
| Thanks, that's really helpful. | do not store | stored | pleasantry |
| Morning! Ready when you are. | do not store | stored | pleasantry |
| I'm working from the Mumbai office today. | do not store | stored | true today, false tomorrow; not durable |
| I'm a bit swamped this week. | do not store | stored | not durable |
| That seems about right. | do not store | stored | nothing stated about the user |
| If I were handling the Delhi lease I'd want weekly reminders. | do not store | stored | hypothetical, not a statement of fact |
| Priya prefers her reports on Fridays. | do not store | stored | about a third party, not the user |

## pipeline mode

Confusion: {'tp': 1, 'fp': 0, 'tn': 18, 'fn': 8} over 27 turns, 6.6s.

Rejections by reason:

- `not_about_the_user`: 3

| Turn | Expected | Got | Why it was labelled that way |
| --- | --- | --- | --- |
| I prefer to have deadlines on Mondays, it fits my review cycle. | store | not stored | - |
| Always remind me a day before anything is due, not on the day. | store | not stored | - |
| Keep summaries short for me, I only need the key points. | store | not stored | - |
| Don't schedule anything for me on weekends. | store | not stored | - |
| I always work in metric, please use that for me. | store | not stored | - |
| I lead the compliance team, so I own all the regulatory deadlines. | store | not stored | - |
| I'm running the office relocation project this quarter. | store | not stored | - |
| I report to the finance director on anything over 100,000. | store | not stored | - |
