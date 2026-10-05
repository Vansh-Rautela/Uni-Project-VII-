# Dataset card

> **This data is synthetic.** It was generated from templates with controlled
> variation, then hand-reviewed in two passes. It is **not** real user data,
> and no part of it came from a real person. Every number measured on it
> should be read as an upper bound on real-world performance — see
> [Limitations](#limitations), which is the most important section of this
> card.

Regenerate everything, including this card's numbers:

```bash
make nlp-data          # generate + lock the frozen test split
make nlp-stats         # print every statistic quoted below
```

Seed `20251005`. The same seed reproduces the same files byte for byte.

---

## What it contains

Three labelled sets, because the NLP layer makes three different kinds of
prediction and they need separate measurement.

| Set | Rows | What it labels |
| --- | ---: | --- |
| `single_turn/` | **1,425** | Intent (10 classes) and entity spans (8 BIO tags) |
| `multi_turn/` | **240** | Reference links: which pronoun points at which earlier span, plus the resolved standalone query |
| `ambiguity/` | **260** | Ambiguous vs clear, with the missing slots and whether a reference is unresolved |

### Single-turn: intent distribution

| Intent | train | val | test | total |
| --- | ---: | ---: | ---: | ---: |
| `ask_document_question` | 105 | 23 | 22 | 150 |
| `extract_information` | 105 | 23 | 22 | 150 |
| `summarise` | 105 | 23 | 22 | 150 |
| `compare_documents` | 105 | 23 | 22 | 150 |
| `create_task` | 105 | 23 | 22 | 150 |
| `update_task` | 105 | 23 | 22 | 150 |
| `list_tasks` | 105 | 23 | 22 | 150 |
| `set_reminder` | 105 | 23 | 22 | 150 |
| `analyse_tasks` | 105 | 23 | 22 | 150 |
| `chitchat_or_other` | 46 | 10 | 19 | **75** |
| **Total** | **991** | **217** | **217** | **1,425** |

`chitchat_or_other` is half the size of the others and that is deliberate.
The generator deduplicates on an utterance's *core form* — lead-ins, casing
and punctuation stripped — so a class cannot be padded to a target with typo
variants of the same sentence. Chitchat has genuinely fewer distinct surface
forms in the template set, so it stops at its real ceiling of 75 rather than
being inflated to 150. An earlier version did pad it, and produced 150
examples from only 61 distinct cores with one repeated ten times; that would
have made the class look far easier to classify than it is.

### Single-turn: entity spans

| Tag | Count |
| --- | ---: |
| `DOCUMENT_REF` | 700 |
| `DATE_TIME_EXPR` | 420 |
| `TASK_REF` | 221 |
| `STATUS` | 187 |
| `TASK_TITLE` | 182 |
| `REFERENCE_PRONOUN` | 167 |
| `PRIORITY` | 136 |
| `PERSON` | 50 |
| **Total** | **2,063** |

Mean 1.45 spans per example. `PERSON` is the rarest tag at 50 instances; per-tag
F1 for it should be read with that denominator in mind.

### Composition

| Property | Value |
| --- | --- |
| Style mix | neutral 928, casual 230, terse 136, formal 131 |
| With character noise | 293 (21%) |
| Multi-step utterances | 90 |
| Mean length | 48.3 characters |

### Multi-turn

240 two-turn dialogues: 157 pronoun references, 73 elliptical follow-ups, 10
definite descriptions. Each carries the antecedent span, the referring span,
and the resolved standalone query that reference resolution should produce.

### Ambiguity

260 utterances, balanced 130 ambiguous / 130 clear. Of the ambiguous ones, 97
contain an unresolved reference and 95 are missing a required slot (many have
both). Each ambiguous row carries its reason and a candidate clarification
question.

---

## How it was made

### 1. Templates, not model-generated text

Utterances come from **130 templates** across the ten intents, filled from
curated slot vocabularies. This was chosen over asking an LLM to produce and
label text for one reason: **filling a slot tells you exactly which characters
an entity occupies**, so every entity span is correct by construction. A model
asked to annotate free text produces plausible-looking spans that are wrong
often enough to matter, and verifying them costs as much as writing them.

The cost of this choice is variety, and it is a real cost — see Limitations.

### 2. Controlled variation

Three passes, each separately recorded so its effect can be measured:

- **Style.** Every template is tagged `neutral`, `casual`, `formal` or
  `terse`. The error analysis breaks accuracy down by style, because a
  classifier that only works on well-formed requests will fail on real users.
- **Lead-ins.** 30% of examples get a conversational opener (`hey, `,
  `ok so `, `could you `). Not applied to `chitchat_or_other`, where they
  produce nonsense like *"i need you to hi there"*.
- **Character noise.** 21% get a typo, lowercasing, a dropped character or
  lost punctuation. **Noise is never applied inside a labelled span**, and the
  generator adjusts offsets as it edits, so a noisy example is still a
  correctly labelled one.

### 3. Deduplication on core form

An utterance's *core* is itself with lead-ins, casing and punctuation removed.
Deduplication is on the core of the **pre-noise** text, so a typo cannot make
one sentence count as two.

### 4. A test split that is disjoint in both templates and vocabulary

This is the most important design decision in the dataset, and it was made
*because* the first version measured the wrong thing.

Train and validation are drawn from **104 templates** and one entity
vocabulary. The test split is drawn from **38 different templates** and a
**disjoint open-class vocabulary**. No phrasing and no document name, task
title, task reference or person name is shared between training and test.

Only *open* classes are held out. `PRIORITY`, `STATUS` and
`REFERENCE_PRONOUN` are genuinely closed sets in this domain — there are only
so many ways to say "urgent" — so holding values out of them would measure
nothing real. `DATE_TIME_EXPR` is also shared: generalising over date forms is
the deterministic normaliser's job, not the tagger's. `chitchat_or_other` has
only two templates and cannot be split, so it relies on held-out *fillers*
instead.

**Why it matters, measured.** On the earlier shared-split version:

| Model | Validation (seen) | Test (held out) | Gap |
| --- | ---: | ---: | ---: |
| TF-IDF + LogReg, intent accuracy | 0.991 | 0.719 | **−0.272** |
| Regex + gazetteer, entity F1 | 0.976 | 0.588 | **−0.388** |

With a shared split, TF-IDF reached 0.968 on test and a gazetteer reached
0.972 — both tasks looked nearly solved, and a fine-tuned model in Phase 3
would have had no headroom to demonstrate anything. The gap above is what the
NLP layer actually has to close, and it only became visible once the splits
were made disjoint.

The cost is that every reported number is lower. That is the point.

### 5. Frozen test set

The test split's SHA-256 is recorded in `nlp/data/test.lock`, and
`make nlp-check` fails if it changes. That turns "the test set is frozen and
never used for tuning" from an intention into something CI can enforce.

---

## Hand review

Two passes, each a stratified sample read line by line.

**Pass 1 — 40 examples (4 per intent).** Found three defect classes, all of
them generator bugs rather than isolated bad rows:

1. **A document compared with itself** — *"are the liability limits the same
   in the vendor notice and the vendor notice?"*. Repeated slots were filled
   independently. Fixed: a slot repeated within one template now draws
   distinct values.
2. **Double prepositions** — *"How many did I finish before at 9am?"*,
   *"Anything due before in three days?"*. Some temporal fillers carry their
   own preposition. Fixed: `DATE_BARE` (bare forms) was split from
   `DATE_TIME_EXPR` (forms carrying a preposition), and templates that supply
   their own preposition now use `DATE_BARE`. Both map to the same entity tag.
3. **Nonsensical chitchat** — *"i need you to hi there"*. Fixed: lead-ins are
   no longer applied to that class.

**Pass 2 — 30 examples (3 per intent), fresh sample.** No defects found. Both
earlier defect classes verified absent across the whole dataset
programmatically: 0 self-comparisons, 0 genuine double prepositions, 0
invalid spans. These checks are now tests
(`backend/tests/test_nlp_dataset.py`), so a regression fails the suite rather
than waiting for the next review.

**A gap the statistics caught, not the reading.** After pass 2,
`REFERENCE_PRONOUN` had **zero** instances in the single-turn data — pronouns
only appeared in the multi-turn set, so an entity tagger trained on
single-turn data could never have predicted the tag. Sixteen pronoun-bearing
templates were added; it now has 167 instances.

**What hand review here does and does not mean.** 70 of 1,425 rows (4.9%) were
read individually. Because the data is template-generated, a defect found in
one row is almost always a defect in a *template* and therefore in many rows —
which is why a small sample was enough to find three systematic problems. It
is **not** equivalent to verifying 1,425 independent labels, and this card
does not claim that.

---

## Labelling conventions

- **One intent per utterance.** Multi-step requests are labelled with their
  *leading* intent and carry `is_multi_step: true` plus `sub_intents`. Making
  "multi-step" a flat class would collide with its own components — *"find the
  deadline and create a task"* is both `extract_information` and
  `create_task`.
- **No `needs_clarification` intent.** Ambiguity is a property of an utterance
  *in context*, measured by the separate ambiguity set. As a flat class it
  would double-count and annotator agreement would be poor.
- **Temporal spans include a preposition when the surface form carries one.**
  `by the end of the month` is one span, not `the end of the month`. The
  deterministic normaliser consumes the whole span.
- **`TASK_REF` vs `TASK_TITLE`.** A reference *to* an existing task
  (`the compliance task`) is not a title *for* a new one
  (`deliver the compliance report`). The two most failure-prone tools —
  `update_task` and `set_reminder` — need the former.
- **No tag for the extraction target.** *"the deadline"* in *"what is the
  deadline in the lease"* is unlabelled: the resolved standalone query already
  carries it to retrieval, so a ninth tag would dilute per-tag F1 for no
  downstream consumer.

---

## Limitations

Read these before quoting any number measured on this data.

1. **It is synthetic.** Template-generated text is more regular than real user
   input: consistent vocabulary, predictable structure, a fixed set of
   entities. **Numbers measured here are an upper bound.** A classifier
   reaching 95% on this test set should not be expected to reach 95% on real
   users.

2. **Generalisation is measured against held-out templates and vocabulary, but
   both come from the same author.** The 38 test templates are disjoint from
   the 104 training ones, but they were written by the same person in the same
   sitting, so they share assumptions about how people phrase requests. Real
   users will phrase things in ways no template in either set anticipates.
   This is a meaningfully stronger design than a shared split — see §4 — but
   it is not a substitute for real held-out user data.

3. **The class balance is artificial.** Nine intents at exactly 150 is a
   generator target, not a real-world prior. Real traffic would be dominated
   by a few intents. Macro-F1 is therefore the honest headline metric, and
   accuracy on this data overstates what accuracy would be in deployment.

4. **The held-out vocabulary is small.** Test draws from 4 document
   references, 3 task titles, 2 task references and 2 person names. Entity
   scores on test therefore have wide error bars: misreading a single
   held-out document name moves `DOCUMENT_REF` recall by several points.

5. **Only one language and one domain.** English, in a documents-and-tasks
   setting. Nothing here says anything about other domains.

6. **The LLM few-shot baseline is advantaged, slightly.** Its few-shot
   exemplars are drawn from the training split of the same template
   distribution. The bias runs *toward* the LLM baseline and therefore
   *against* the project's thesis that fine-tuning helps — a conservative
   direction, but stated so it is not mistaken for neutrality.

7. **`PERSON` has 50 instances** across the whole dataset and 2 distinct
   held-out values in test. Per-tag F1 for it is the noisiest number in any
   report here.

8. **`chitchat_or_other` has 75 rows, half the other classes.** It is also the
   only class whose test split reuses its training templates. Its scores are
   the least comparable of the ten.

---

## Files

```
nlp/data/
  single_turn/{train,val,test}.jsonl    intent + entity spans
  multi_turn/{train,val,test}.jsonl     reference links + resolved query
  ambiguity/{train,val,test}.jsonl      ambiguous/clear + reason
  test.lock                             SHA-256 of each frozen test split
  fillers.py  templates.py              the generator's vocabulary and grammar
  generate.py  dialogues.py  stats.py   generation and reporting
```

Each `single_turn` row:

```json
{
  "id": "set_reminder-0042",
  "text": "Remind me about the compliance task the 14th.",
  "intent": "set_reminder",
  "spans": [
    {"label": "TASK_REF", "start": 17, "end": 36, "text": "the compliance task"},
    {"label": "DATE_TIME_EXPR", "start": 37, "end": 46, "text": "the 14th"}
  ],
  "source": "template",
  "style": "neutral",
  "is_multi_step": false,
  "sub_intents": [],
  "hand_reviewed": false
}
```
