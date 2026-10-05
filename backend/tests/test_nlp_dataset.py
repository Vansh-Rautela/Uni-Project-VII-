"""Dataset integrity and the experimental design it depends on.

These assert the properties the dataset card claims. A card that claims a
disjoint test split and a dataset that does not have one is worse than no
card, so the claims are tested rather than asserted in prose.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from nlp.data.fillers import OPEN_CLASS_SLOTS, split_vocabulary
from nlp.data.generate import core_form, generate, read_jsonl
from nlp.data.templates import TEMPLATES, split_templates, templates_by_intent
from nlp.schema import ENTITIES, INTENTS, Example

DATA = Path(__file__).resolve().parents[2] / "nlp" / "data" / "single_turn"
SEED = 20251005


@pytest.fixture(scope="module")
def splits() -> dict[str, list[Example]]:
    if not (DATA / "train.jsonl").exists():
        pytest.skip("dataset not generated; run `make nlp-data`")
    return {name: read_jsonl(DATA / f"{name}.jsonl") for name in ("train", "val", "test")}


# --- integrity ------------------------------------------------------------


def test_every_span_matches_its_characters(splits: dict[str, list[Example]]) -> None:
    """The text recorded in a span must be the text at its offsets. A typo
    pass that shifted an offset without shifting the label would show here."""
    for split in splits.values():
        for example in split:
            example.validate()


def test_labels_are_in_the_schema(splits: dict[str, list[Example]]) -> None:
    for split in splits.values():
        for example in split:
            assert example.intent in INTENTS
            assert all(s.label in ENTITIES for s in example.spans)


def test_every_entity_tag_appears(splits: dict[str, list[Example]]) -> None:
    """A tag with no instances cannot be learned. REFERENCE_PRONOUN was
    missing entirely until the statistics caught it."""
    present = {s.label for split in splits.values() for e in split for s in e.spans}
    assert present == set(ENTITIES), f"tags with no instances: {set(ENTITIES) - present}"


def test_no_duplicate_ids(splits: dict[str, list[Example]]) -> None:
    ids = [e.id for split in splits.values() for e in split]
    assert len(ids) == len(set(ids))


def test_every_split_carries_every_intent(splits: dict[str, list[Example]]) -> None:
    for name, split in splits.items():
        present = {e.intent for e in split}
        assert present == set(INTENTS), f"{name} is missing {set(INTENTS) - present}"


def test_no_example_is_a_restyled_duplicate(splits: dict[str, list[Example]]) -> None:
    """Deduplication is on core form, so no two examples differ only by
    lead-in, casing or punctuation."""
    cores = [core_form(e.text) for split in splits.values() for e in split]
    assert len(cores) == len(set(cores))


# --- the experimental design ---------------------------------------------


def test_test_split_uses_held_out_entity_values(splits: dict[str, list[Example]]) -> None:
    """Open-class entity values in test must never appear in training.

    Without this, entity extraction is dictionary lookup: a gazetteer built
    from the generator's own vocabulary scores F1 0.97.
    """
    for label in ("DOCUMENT_REF", "TASK_REF", "TASK_TITLE", "PERSON"):
        train_values = {
            s.text.lower() for e in splits["train"] for s in e.spans if s.label == label
        }
        test_values = {s.text.lower() for e in splits["test"] for s in e.spans if s.label == label}
        assert test_values, f"{label} has no instances in test"
        assert not (train_values & test_values), (
            f"{label} values leak into test: {train_values & test_values}"
        )


def test_closed_class_values_are_shared() -> None:
    """Holding values out of a genuinely closed set would measure nothing:
    there are only so many ways to say "urgent"."""
    train_pool, test_pool = split_vocabulary(SEED)
    for slot in ("PRIORITY", "STATUS", "REFERENCE_PRONOUN"):
        assert train_pool[slot] == test_pool[slot]


def test_open_class_pools_are_disjoint() -> None:
    train_pool, test_pool = split_vocabulary(SEED)
    for slot in OPEN_CLASS_SLOTS:
        assert not (set(train_pool[slot]) & set(test_pool[slot])), slot
        assert train_pool[slot] and test_pool[slot], slot


def test_templates_are_disjoint_where_they_can_be() -> None:
    """Test phrasings must be unseen, so intent classification measures
    generalisation rather than template recognition."""
    train_templates, test_templates, shared = split_templates(SEED)
    train_texts = {t.text for t in train_templates}
    test_texts = {t.text for t in test_templates}
    overlap = train_texts & test_texts
    shared_texts = {t.text for t in TEMPLATES if t.intent.value in shared}
    assert overlap <= shared_texts, f"unexpected template overlap: {overlap - shared_texts}"
    # Only an intent with too few templates to split may share them.
    grouped = {intent.value: ts for intent, ts in templates_by_intent().items()}
    for intent in shared:
        assert len(grouped[intent]) < 4


# --- generator behaviour --------------------------------------------------


def test_generation_is_reproducible() -> None:
    first = generate(SEED, 10)
    second = generate(SEED, 10)
    assert [e.text for e in first] == [e.text for e in second]
    assert [[s.start for s in e.spans] for e in first] == [
        [s.start for s in e.spans] for e in second
    ]


def test_a_repeated_slot_draws_distinct_values() -> None:
    """Found by hand review: "compare the vendor notice and the vendor notice"."""
    examples = generate(SEED, 60)
    for example in examples:
        if example.intent != "compare_documents":
            continue
        documents = [s.text for s in example.spans if s.label == "DOCUMENT_REF"]
        assert len(documents) == len(set(documents)), example.text


def test_noise_never_corrupts_a_label() -> None:
    """Character edits adjust offsets as they go, so a noisy example is still
    a correctly labelled one."""
    noisy = [e for e in generate(SEED, 80) if e.source == "template+noise"]
    assert noisy, "the generator produced no noisy examples"
    for example in noisy:
        example.validate()


def test_chitchat_gets_no_lead_in() -> None:
    """Lead-ins do not compose with greetings: "i need you to hi there"."""
    for example in generate(SEED, 60):
        if example.intent == "chitchat_or_other":
            assert not example.text.lower().startswith(
                ("i need you to ", "could you ", "quick one -- ")
            ), example.text
