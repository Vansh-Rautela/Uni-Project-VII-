"""Generate the labelled dataset.

Lifecycle role: produces `nlp/data/` from templates plus controlled variation.

**Why templates rather than asking a model to label free text.** Filling a
slot tells you exactly which characters an entity occupies, so entity spans
are correct by construction. A model asked to annotate free text produces
plausible-looking spans that are wrong often enough to matter, and verifying
them costs as much as writing them.

**The honest caveat**, repeated in the dataset card: template-generated text
is less varied than real user input, so numbers measured here are an
*upper* bound on real-world performance. Style variation, lead-ins and
character noise narrow the gap but do not close it.

Noise is applied as a separate pass that adjusts entity offsets as it edits,
so a typo never silently corrupts a label. Everything is seeded: the same seed
reproduces the same dataset, byte for byte.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from nlp.data.fillers import (
    CHITCHAT,
    LEAD_INS,
    PLAIN_SLOTS,
    SLOT_FILLERS,
    split_vocabulary,
)
from nlp.data.templates import TEMPLATES, Template, split_templates
from nlp.schema import Example, Intent, Span

DATA_DIR = Path(__file__).resolve().parent
SLOT_RE = re.compile(r"\{([A-Z_]+)\}")

#: Share of examples that receive character-level noise.
NOISE_RATE = 0.22
#: Share that receive a conversational lead-in.
LEAD_IN_RATE = 0.30

TARGET_PER_INTENT = 150
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}


def core_form(text: str) -> str:
    """An utterance stripped to its identity: no lead-in, no punctuation, no
    case, no whitespace. Two strings with the same core are the same example
    wearing different clothes."""
    lowered = text.lower().strip()
    for lead in sorted((lead for lead in LEAD_INS if lead), key=len, reverse=True):
        if lowered.startswith(lead):
            lowered = lowered[len(lead) :]
            break
    return re.sub(r"[^a-z0-9]", "", lowered)


@dataclass
class Built:
    text: str
    spans: list[Span]


def pick(
    slot: str,
    rng: random.Random,
    used: dict[str, set[str]],
    pool: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Choose a filler, avoiding one already used for the same slot.

    A template with two ``{DOCUMENT_REF}`` slots must not produce "compare the
    vendor notice and the vendor notice" -- found by hand review, see
    nlp/DATASET_CARD.md.
    """
    options = (pool or SLOT_FILLERS)[slot]
    taken = used.setdefault(slot, set())
    available = [o for o in options if o not in taken]
    value = rng.choice(available or list(options))
    taken.add(value)
    return value


def fill(
    template: Template,
    rng: random.Random,
    pool: dict[str, tuple[str, ...]] | None = None,
) -> Built:
    """Fill one template, recording a span for every entity slot."""
    text_parts: list[str] = []
    spans: list[Span] = []
    used: dict[str, set[str]] = {}
    cursor = 0
    position = 0

    for match in SLOT_RE.finditer(template.text):
        literal = template.text[position : match.start()]
        text_parts.append(literal)
        cursor += len(literal)

        slot = match.group(1)
        if slot == "CHITCHAT":
            value = rng.choice((pool or {}).get("CHITCHAT") or CHITCHAT)
        elif slot in SLOT_FILLERS:
            value = pick(slot, rng, used, pool)
            # DATE_BARE is a surface variant of DATE_TIME_EXPR, not a tag.
            label = "DATE_TIME_EXPR" if slot == "DATE_BARE" else slot
            spans.append(Span(label=label, start=cursor, end=cursor + len(value), text=value))
        elif slot in PLAIN_SLOTS:
            value = rng.choice(PLAIN_SLOTS[slot])
        else:  # pragma: no cover - a typo in a template
            raise ValueError(f"unknown slot {slot!r} in template {template.text!r}")

        text_parts.append(value)
        cursor += len(value)
        position = match.end()

    text_parts.append(template.text[position:])
    return Built(text="".join(text_parts), spans=spans)


def shift(spans: list[Span], at: int, delta: int) -> list[Span]:
    """Move spans to follow an edit of ``delta`` characters at ``at``."""
    moved: list[Span] = []
    for span in spans:
        start = span.start + delta if span.start >= at else span.start
        end = span.end + delta if span.end > at else span.end
        moved.append(Span(label=span.label, start=start, end=end, text=span.text))
    return moved


def in_any_span(spans: list[Span], index: int) -> bool:
    return any(s.start <= index < s.end for s in spans)


def add_lead_in(built: Built, rng: random.Random) -> Built:
    lead = rng.choice(LEAD_INS)
    if not lead:
        return built
    text = lead + built.text[0].lower() + built.text[1:] if built.text else lead
    return Built(text=text, spans=shift(built.spans, 0, len(lead)))


def add_noise(built: Built, rng: random.Random) -> Built:
    """Typos, casing and punctuation -- never inside a labelled span.

    Keeping edits outside spans means the entity text in the record always
    matches the characters at its offsets, so a noisy example is still a
    correctly labelled one.
    """
    text, spans = built.text, list(built.spans)
    choice = rng.random()

    if choice < 0.30:  # lose the trailing punctuation
        if text and text[-1] in ".?!":
            text = text[:-1]
    elif choice < 0.55:  # all lowercase, offsets unchanged
        lowered = list(text)
        for i, ch in enumerate(lowered):
            if not in_any_span(spans, i):
                lowered[i] = ch.lower()
        text = "".join(lowered)
    elif choice < 0.80:  # transpose two adjacent letters outside any span
        candidates = [
            i
            for i in range(len(text) - 1)
            if text[i].isalpha()
            and text[i + 1].isalpha()
            and not in_any_span(spans, i)
            and not in_any_span(spans, i + 1)
        ]
        if candidates:
            i = rng.choice(candidates)
            text = text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    else:  # drop a character outside any span
        candidates = [
            i for i in range(len(text)) if text[i].isalpha() and not in_any_span(spans, i)
        ]
        if candidates:
            i = rng.choice(candidates)
            text = text[:i] + text[i + 1 :]
            spans = shift(spans, i, -1)

    return Built(text=text, spans=spans)


def generate(
    seed: int,
    target_per_intent: int = TARGET_PER_INTENT,
    pool: dict[str, tuple[str, ...]] | None = None,
    id_prefix: str = "",
    templates: list[Template] | None = None,
) -> list[Example]:
    rng = random.Random(seed)
    by_intent: dict[Intent, list[Template]] = {intent: [] for intent in Intent}
    for template in templates if templates is not None else TEMPLATES:
        by_intent[template.intent].append(template)

    examples: list[Example] = []
    seen: set[str] = set()
    counter = Counter[str]()

    for intent, templates in by_intent.items():
        if not templates:  # pragma: no cover
            continue
        attempts = 0
        made = 0
        # Cap attempts so an intent with few distinct surface forms (chitchat)
        # stops rather than looping; the real count is reported, not padded.
        while made < target_per_intent and attempts < target_per_intent * 40:
            attempts += 1
            template = rng.choice(templates)
            built = fill(template, rng, pool)
            # Lead-ins do not compose with greetings: "i need you to hi
            # there" is noise, not natural variation.
            if intent is not Intent.CHITCHAT_OR_OTHER and rng.random() < LEAD_IN_RATE:
                built = add_lead_in(built, rng)

            # Deduplicate on the core form of the *pre-noise* utterance.
            # Keying on the final text would let a typo make "tell me a joek"
            # count as distinct from "tell me a joke", padding a thin class to
            # the target with variants that measure nothing. An intent that
            # runs out of distinct cores stops short, and the real
            # (unbalanced) counts are what gets reported.
            key = core_form(built.text)
            if not key or key in seen:
                continue
            seen.add(key)

            source = "template"
            if rng.random() < NOISE_RATE:
                built = add_noise(built, rng)
                source = "template+noise"
            counter[intent.value] += 1
            example = Example(
                id=f"{id_prefix}{intent.value}-{counter[intent.value]:04d}",
                text=built.text,
                intent=intent.value,
                spans=sorted(built.spans, key=lambda s: s.start),
                source=source,
                style=template.style,
                is_multi_step=template.is_multi_step,
                sub_intents=tuple(i.value for i in template.sub_intents),
            )
            example.validate()
            examples.append(example)
            made += 1

    rng.shuffle(examples)
    return examples


def split_train_val(examples: list[Example], seed: int) -> dict[str, list[Example]]:
    """Split train/val by intent so both carry every class.

    The test split is generated separately, from held-out entity values, and
    is never produced by this function.
    """
    rng = random.Random(seed + 1)
    grouped: dict[str, list[Example]] = {}
    for example in examples:
        grouped.setdefault(example.intent, []).append(example)

    splits: dict[str, list[Example]] = {"train": [], "val": []}
    share = SPLIT["train"] / (SPLIT["train"] + SPLIT["val"])
    for intent_examples in grouped.values():
        shuffled = list(intent_examples)
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * share)
        splits["train"].extend(shuffled[:cut])
        splits["val"].extend(shuffled[cut:])

    for name in splits:
        rng.shuffle(splits[name])
    return splits


def write_jsonl(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_json(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as handle:
        return [Example.from_json(json.loads(line)) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20251005)
    parser.add_argument("--per-intent", type=int, default=TARGET_PER_INTENT)
    args = parser.parse_args()

    # Train and validation draw from one entity vocabulary; the test split
    # draws from a disjoint one, so entity extraction measures generalisation
    # to unseen values rather than dictionary lookup (see nlp/DATASET_CARD.md).
    train_pool, test_pool = split_vocabulary(args.seed)
    train_templates, test_templates, shared = split_templates(args.seed)
    trainval_target = round(args.per_intent * (SPLIT["train"] + SPLIT["val"]))
    test_target = round(args.per_intent * SPLIT["test"])

    trainval = generate(args.seed, trainval_target, train_pool, templates=train_templates)
    splits = split_train_val(trainval, args.seed)
    splits["test"] = generate(
        args.seed + 500, test_target, test_pool, id_prefix="t-", templates=test_templates
    )
    examples = [e for split in splits.values() for e in split]

    out = DATA_DIR / "single_turn"
    for name, split in splits.items():
        write_jsonl(out / f"{name}.jsonl", split)

    print(f"generated {len(examples)} single-turn examples (seed {args.seed})")
    print(
        f"templates: {len(train_templates)} train / {len(test_templates)} test"
        + (f"  (shared for: {', '.join(shared)})" if shared else "")
    )
    print(
        f"held-out open-class entity values in test: "
        f"{', '.join(sorted(test_pool['DOCUMENT_REF']))}\n"
    )
    print(f"{'intent':<24} {'train':>6} {'val':>5} {'test':>5} {'total':>6}")
    counts = {name: Counter(e.intent for e in split) for name, split in splits.items()}
    for intent in Intent:
        row = [counts[name][intent.value] for name in ("train", "val", "test")]
        print(f"{intent.value:<24} {row[0]:>6} {row[1]:>5} {row[2]:>5} {sum(row):>6}")
    totals = [len(splits[name]) for name in ("train", "val", "test")]
    print(f"{'TOTAL':<24} {totals[0]:>6} {totals[1]:>5} {totals[2]:>5} {sum(totals):>6}")

    noisy = sum(1 for e in examples if e.source == "template+noise")
    print(f"\nwith character noise: {noisy} ({noisy / len(examples):.0%})")
    print(f"multi-step:           {sum(1 for e in examples if e.is_multi_step)}")
    print(f"entity spans:         {sum(len(e.spans) for e in examples)}")
    by_style = Counter(e.style for e in examples)
    print(f"styles:               {dict(by_style)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
