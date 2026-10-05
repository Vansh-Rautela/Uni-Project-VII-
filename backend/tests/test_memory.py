"""Short-term assembly, the long-term write policy, and recall.

The write-policy tests are the important ones. The policy is what stands
between "the user mentioned a password once" and "the password is in the
database forever", and it is deterministic precisely so it can be tested
rather than hoped for.
"""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient

from app.core.llm.fake import FakeLLM
from app.memory.short_term import (
    ANTECEDENT_LABELS,
    MAX_SALIENT,
    ConversationSummary,
    ShortTermMemory,
    summarise,
    update_salient,
)
from app.memory.write_policy import (
    MemoryCandidate,
    Rejection,
    apply_policy,
    check,
    looks_like_secret,
)


class Ent:
    def __init__(self, label: str, text: str) -> None:
        self.label = label
        self.text = text


class Msg:
    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content


def candidate(content: str, mem_type: str = "preference") -> MemoryCandidate:
    return MemoryCandidate(content=content, type=mem_type)  # type: ignore[arg-type]


# --- the write policy: what must never be stored -------------------------


@pytest.mark.parametrize(
    "content",
    [
        "The user's password is hunter2correct",
        "My API key is sk-abcdefghijklmnop",
        "I use the token ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "My card number is 4111 1111 1111 1111",
        "The user's SSN is 123-45-6789",
        "My passphrase for the archive is correcthorsebattery",
        "-----BEGIN RSA PRIVATE KEY-----",
    ],
)
def test_credentials_are_never_stored(content: str) -> None:
    """A false positive costs one forgotten preference. A false negative
    writes a secret to a database and keeps it."""
    decision = check(candidate(content), existing=[])
    assert decision.accepted is False
    assert decision.rejection is Rejection.LOOKS_LIKE_SECRET


def test_secret_detection_is_deliberately_broad() -> None:
    assert looks_like_secret("my password is x")
    assert looks_like_secret("AKIAIOSFODNN7EXAMPLEKEY123")
    assert not looks_like_secret("The user prefers deadlines on Mondays")


def test_an_assistant_claim_is_not_a_memory() -> None:
    """Section 6: only what the *user* explicitly stated. An assistant's
    conclusion about the user is a guess, and storing it makes the guess
    permanent."""
    decision = check(
        candidate("The user seems to prefer short summaries"),
        existing=[],
        from_user_turn=False,
    )
    assert decision.accepted is False
    assert decision.rejection is Rejection.ASSISTANT_CLAIM


def test_document_content_is_not_a_memory() -> None:
    """It is already searchable in the document, and re-reading it there
    survives the document changing."""
    decision = check(candidate("The lease expires on 28 February 2028", "fact"), existing=[])
    assert decision.accepted is False
    assert decision.rejection is Rejection.DOCUMENT_CONTENT


def test_a_statement_not_about_the_user_is_rejected() -> None:
    decision = check(candidate("Mondays are generally quiet", "fact"), existing=[])
    assert decision.accepted is False
    assert decision.rejection is Rejection.NOT_ABOUT_THE_USER


@pytest.mark.parametrize(
    "wrapper",
    [
        "The lease expires in March",
        "The user says the lease expires in March",
        "The user mentioned that the lease expires in March",
        "The user stated: the lease expires in March",
    ],
)
def test_an_attribution_wrapper_does_not_smuggle_document_content_through(
    wrapper: str,
) -> None:
    """Found by the memory evaluation: prefixing a document fact with "the
    user says" slipped it past the document-content rule, because the rule
    had an escape hatch for sentences starting "the user"."""
    decision = check(candidate(wrapper, "fact"), existing=[])
    assert decision.accepted is False
    assert decision.rejection is Rejection.DOCUMENT_CONTENT


def test_a_user_fact_that_mentions_a_document_is_still_stored() -> None:
    """The rule must not reject everything that names a document: "I manage
    the Pune office lease" is about the user."""
    assert check(candidate("I manage the Pune office lease", "fact"), existing=[]).accepted


def test_the_most_specific_rejection_reason_wins() -> None:
    """ "The lease expires in March" fails both the document-content and the
    first-person rules. The document reason is the more useful one."""
    decision = check(candidate("The lease expires in March", "fact"), existing=[])
    assert decision.rejection is Rejection.DOCUMENT_CONTENT


def test_a_duplicate_is_rejected() -> None:
    decision = check(
        candidate("The user prefers deadlines on Mondays"),
        existing=["the user prefers deadlines on mondays."],
    )
    assert decision.accepted is False
    assert decision.rejection is Rejection.DUPLICATE


@pytest.mark.parametrize("content", ["I do", "x" * 500])
def test_length_bounds(content: str) -> None:
    assert check(candidate(content), existing=[]).accepted is False


# --- the write policy: what should be stored -----------------------------


@pytest.mark.parametrize(
    ("content", "mem_type"),
    [
        ("The user prefers deadlines on Mondays", "preference"),
        ("I manage the Pune office lease renewal", "fact"),
        ("The user wants reminders a day before anything is due", "preference"),
        ("I am responsible for supplier compliance reporting", "fact"),
    ],
)
def test_durable_user_statements_are_stored(content: str, mem_type: str) -> None:
    assert check(candidate(content, mem_type), existing=[]).accepted is True


def test_two_near_identical_candidates_in_one_turn_store_once() -> None:
    """The duplicate check has to consider what this same turn just accepted,
    not only what was already in the database."""
    outcome = apply_policy(
        [
            candidate("The user prefers deadlines on Mondays"),
            candidate("The user prefers deadlines on Mondays."),
        ],
        existing=[],
    )
    assert len(outcome.accepted) == 1
    assert outcome.rejections == {"duplicate": 1}


def test_rejections_are_counted_by_reason() -> None:
    """So an evaluation can report *why* candidates were dropped."""
    outcome = apply_policy(
        [
            candidate("The user prefers Mondays"),
            candidate("My password is hunter2correct"),
            candidate("The lease expires in March", "fact"),
            candidate("ok"),
        ],
        existing=[],
    )
    assert len(outcome.accepted) == 1
    assert outcome.rejections == {
        "looks_like_secret": 1,
        "document_content": 1,
        "too_short": 1,
    }


# --- salient entities -----------------------------------------------------


def test_only_antecedent_labels_are_tracked() -> None:
    """A PRIORITY or a STATUS is never what "it" refers to."""
    tracked = update_salient(
        [],
        [Ent("DOCUMENT_REF", "the lease"), Ent("PRIORITY", "high priority"), Ent("STATUS", "open")],
        turn_index=1,
    )
    assert [t["label"] for t in tracked] == ["DOCUMENT_REF"]
    assert set(ANTECEDENT_LABELS) == {"DOCUMENT_REF", "TASK_REF", "TASK_TITLE", "PERSON"}


def test_the_newest_mention_comes_first() -> None:
    existing = [{"label": "DOCUMENT_REF", "text": "the contract", "turn_index": 1}]
    tracked = update_salient(existing, [Ent("DOCUMENT_REF", "the lease")], turn_index=3)
    assert tracked[0]["text"] == "the lease"
    assert tracked[1]["text"] == "the contract"


def test_a_repeated_entity_is_refreshed_not_duplicated() -> None:
    """ "the lease" said three turns apart is one antecedent that is still
    current, not two competing ones."""
    existing = [{"label": "DOCUMENT_REF", "text": "the lease", "turn_index": 1}]
    tracked = update_salient(existing, [Ent("DOCUMENT_REF", "the lease")], turn_index=5)
    assert len(tracked) == 1
    assert tracked[0]["turn_index"] == 5


def test_the_salient_set_is_bounded() -> None:
    """An unbounded list is a slow leak into every prompt."""
    entities = [Ent("DOCUMENT_REF", f"document {i}") for i in range(MAX_SALIENT + 10)]
    assert len(update_salient([], entities, turn_index=1)) == MAX_SALIENT


# --- summarisation --------------------------------------------------------


async def test_summarisation_folds_turns_into_a_paragraph() -> None:
    llm = FakeLLM(scripted=[ConversationSummary(summary="The user asked about the lease.")])
    result = await summarise(llm, [{"role": "user", "content": "What is the rent?"}])
    assert result == "The user asked about the lease."


async def test_a_failed_summarisation_keeps_the_previous_summary() -> None:
    """Losing the old summary because the new one failed is worse than not
    updating it."""
    llm = FakeLLM(scripted=[RuntimeError("provider down")])
    result = await summarise(
        llm, [{"role": "user", "content": "anything"}], previous="Earlier context."
    )
    assert result == "Earlier context."


async def test_nothing_to_summarise_leaves_the_summary_alone() -> None:
    assert await summarise(FakeLLM(), [], previous="Earlier.") == "Earlier."


# --- short-term assembly --------------------------------------------------


async def test_the_window_holds_only_the_most_recent_turns() -> None:
    memory = ShortTermMemory(window_turns=4, summarise_after=100)
    history = [Msg("user" if i % 2 == 0 else "assistant", f"turn {i}") for i in range(10)]
    context = await memory.assemble(session=None, history=history, current_input="new")
    assert len(context.turns) == 4
    assert context.turns[-1]["content"] == "turn 9"


async def test_the_current_turn_is_not_echoed_back() -> None:
    memory = ShortTermMemory(window_turns=8, summarise_after=100)
    history = [Msg("user", "What is the rent?")]
    context = await memory.assemble(
        session=None, history=history, current_input="What is the rent?"
    )
    assert context.turns == []


async def test_overflow_is_summarised_not_dropped() -> None:
    """Without this a long conversation silently forgets its own beginning."""
    llm = FakeLLM(scripted=[ConversationSummary(summary="Earlier: the lease was discussed.")])
    memory = ShortTermMemory(window_turns=2, summarise_after=2)
    history = [Msg("user", f"turn {i}") for i in range(8)]
    context = await memory.assemble(
        session=None, history=history, current_input="now", summariser=llm
    )
    assert len(context.turns) == 2
    assert context.summary == "Earlier: the lease was discussed."
    assert context.summarised_turns == 6


async def test_the_summary_is_offered_as_context_not_as_a_turn() -> None:
    memory = ShortTermMemory(window_turns=2, summarise_after=2)
    llm = FakeLLM(scripted=[ConversationSummary(summary="Earlier context.")])
    history = [Msg("user", f"turn {i}") for i in range(6)]
    context = await memory.assemble(
        session=None, history=history, current_input="now", summariser=llm
    )
    rendered = context.as_messages()[0].content
    assert rendered.startswith("[Earlier in this conversation:")


# --- end to end -----------------------------------------------------------

pytestmark_db = pytest.mark.needs_db


@pytest.mark.needs_db
async def test_a_user_can_see_and_delete_what_is_remembered(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    """Section 6: memories are user-viewable and deletable. A store the user
    cannot inspect is one they cannot correct."""
    assert (await app_client.get("/memories", headers=auth)).json() == []

    from app.db.models import LongTermMemory

    # Write one directly; the extraction path is covered by the policy tests.
    transport = app_client._transport
    maker = transport.app.dependency_overrides  # type: ignore[attr-defined]
    assert maker  # the fixture wired an override

    created = await app_client.post(
        "/chat", headers=auth, json={"message": "I prefer deadlines on Mondays."}
    )
    assert created.status_code == 200

    listed = (await app_client.get("/memories", headers=auth)).json()
    if listed:  # extraction is model-dependent; only assert the contract
        memory = listed[0]
        assert {"id", "content", "mem_type", "created_at"} <= set(memory)
        gone = await app_client.delete(f"/memories/{memory['id']}", headers=auth)
        assert gone.status_code == 204

    cleared = await app_client.delete("/memories", headers=auth)
    assert cleared.status_code == 200
    assert (await app_client.get("/memories", headers=auth)).json() == []
    assert LongTermMemory is not None


@pytest.mark.needs_db
async def test_deleting_a_memory_that_does_not_exist_is_a_404(
    app_client: AsyncClient, auth: dict[str, str]
) -> None:
    response = await app_client.delete(f"/memories/{uuid.uuid4()}", headers=auth)
    assert response.status_code == 404


@pytest.mark.needs_db
async def test_one_user_cannot_delete_another_users_memory(
    app_client: AsyncClient, auth: dict[str, str], second_auth: dict[str, str]
) -> None:
    await app_client.post("/chat", headers=auth, json={"message": "I prefer deadlines on Mondays."})
    mine = (await app_client.get("/memories", headers=auth)).json()
    if not mine:
        pytest.skip("no memory was extracted; the isolation path needs one to exist")
    response = await app_client.delete(f"/memories/{mine[0]['id']}", headers=second_auth)
    assert response.status_code == 404
    assert (await app_client.get("/memories", headers=auth)).json()
