"""Slot fillers for the template generator.

Lifecycle role: the vocabulary the dataset is built from. Every filler here
is drawn from the anchor use case -- documents, deadlines, tasks, reminders --
so the dataset matches the system that will be measured on it.

Three deliberate properties:

* **Variety within a slot, not across slots.** ``DOCUMENT_REF`` covers
  filenames, definite descriptions and ordinals, because all three appear in
  real requests and a classifier that only sees one generalises badly.
* **Deliberate confusables.** "the report" is a document; "the report task" is
  a task reference. If the two never collide in the data, entity F1 is
  measuring an easier problem than the real one.
* **Realistic noise.** Typos, lowercase, missing punctuation and filler words
  are applied as a separate pass so their effect can be reported.
"""

from __future__ import annotations

DOCUMENT_REF: tuple[str, ...] = (
    "the lease",
    "the amendment",
    "the service agreement",
    "the insurance certificate",
    "the handover pack",
    "amendment-2.pdf",
    "service-agreement.docx",
    "the third file",
    "the contract",
    "the lease agreement",
    "the vendor notice",
    "the compliance report",
    "the invoice",
    "the policy document",
    "the NDA",
    "lease.pdf",
    "contract_v2.docx",
    "vendor-notice.md",
    "q3-report.pdf",
    "the second document",
    "the first file",
    "the document I uploaded",
    "the one from last week",
    "both documents",
)

#: References to tasks that already exist.
#:
#: Deliberately expanded after the first fine-tuning run scored 0.000 on this
#: tag: with only two held-out values, and both of them containing another
#: tag's vocabulary ("the landlord" is a PERSON, "yesterday" is a
#: DATE_TIME_EXPR), the test for TASK_REF was two trick questions rather than
#: a measurement. The pool is now large enough that the held-out set is a
#: sample rather than a coin toss, and most entries do not embed another tag's
#: words -- a few still do, on purpose, because real task names do.
TASK_REF: tuple[str, ...] = (
    "the lease review task",
    "the compliance task",
    "the report task",
    "my overdue one",
    "the task about the invoice",
    "the landlord follow-up",
    "the renewal task",
    "that task",
    "the one I added yesterday",
    "my first task",
    "the insurance task",
    "the deposit task",
    "the inspection booking",
    "the quarterly return task",
    "the signing task",
    "the handover checklist",
    "the audit prep task",
    "the budget review",
    "the vendor chase",
    "the filing deadline task",
    "my oldest task",
    "the one about the NDA",
    "the escalation item",
    "the onboarding task",
)

TASK_TITLE: tuple[str, ...] = (
    "review the lease",
    "deliver the compliance report",
    "call the landlord",
    "renew the insurance policy",
    "send the signed contract back",
    "check the invoice totals",
    "book the site inspection",
    "file the quarterly return",
    "chase the vendor for a delivery date",
    "read the new policy document",
    "prepare the board summary",
    "pay the deposit",
    "countersign the amendment",
    "update the asset register",
    "schedule the handover walkthrough",
    "reconcile the utility charges",
    "collect the keys",
    "draft the renewal notice",
    "verify the insurance certificate",
    "archive the old agreements",
    "confirm the service window",
    "submit the compliance declaration",
    "arrange the fire safety check",
    "close out the snagging list",
)

#: Temporal expressions that already carry their own preposition. Use these
#: only where the template does NOT supply one, or you get "due before in
#: three days" -- found by hand review, see nlp/DATASET_CARD.md.
DATE_TIME_EXPR: tuple[str, ...] = (
    "tomorrow",
    "tomorrow morning",
    "tomorrow evening",
    "next Friday",
    "this Friday",
    "next Monday",
    "the 14th",
    "the 3rd",
    "on 12 March",
    "in two weeks",
    "in three days",
    "by the end of the month",
    "at 9am",
    "at 5:30pm",
    "next week",
    "end of day",
    "the first of next month",
)

#: Bare temporal expressions for templates that supply their own preposition
#: ("due before {DATE_BARE}", "for {DATE_BARE}"). Same entity label.
DATE_BARE: tuple[str, ...] = (
    "tomorrow",
    "tomorrow morning",
    "tomorrow evening",
    "next Friday",
    "this Friday",
    "next Monday",
    "the 14th",
    "the 3rd",
    "12 March",
    "two weeks from now",
    "three days from now",
    "the end of the month",
    "9am",
    "5:30pm",
    "next week",
    "end of day",
    "the first of next month",
    "Monday",
    "Friday afternoon",
)

PRIORITY: tuple[str, ...] = (
    "high priority",
    "urgent",
    "low priority",
    "top priority",
    "medium priority",
    "not urgent",
)

STATUS: tuple[str, ...] = (
    "done",
    "complete",
    "open",
    "overdue",
    "in progress",
    "still open",
    "finished",
    "cancelled",
)

PERSON: tuple[str, ...] = (
    "Priya",
    "Ananya",
    "Mr Shah",
    "the landlord",
    "the vendor",
    "Rahul",
    "the compliance officer",
    "Dr Menon",
    "our solicitor",
    "Kavya",
    "Mr Iyer",
    "Nikhil",
    "the facilities manager",
    "Ms Fernandes",
    "Arjun",
    "the building surveyor",
    "Dr Kulkarni",
    "our accountant",
    "Sneha",
    "the managing agent",
)

REFERENCE_PRONOUN: tuple[str, ...] = (
    "it",
    "that",
    "this",
    "the previous one",
    "the same",
    "that one",
    "them",
)

#: Things being extracted. Deliberately *not* a labelled entity: the resolved
#: standalone query already carries it to retrieval, so a span would add a
#: ninth tag and dilute per-tag F1 for no downstream consumer
#: (docs/DECISIONS.md #21).
EXTRACT_TARGET: tuple[str, ...] = (
    "the deadline",
    "the notice period",
    "the rent amount",
    "the termination clause",
    "the start date",
    "the penalty for late payment",
    "the renewal terms",
    "the payment schedule",
    "the delivery window",
    "the governing law",
)

#: Groupings for task statistics.
GROUPING: tuple[str, ...] = (
    "status",
    "priority",
    "due date",
    "document",
    "week",
)

ASPECT: tuple[str, ...] = (
    "payment terms",
    "termination clauses",
    "notice periods",
    "delivery obligations",
    "liability limits",
)

#: The out-of-scope class. It needs more surface variety than any other
#: intent, not less: it is the only class defined by what it is *not*, so a
#: thin pool makes it look artificially easy to classify. Four groups --
#: greetings, acknowledgements, capability questions, and genuinely
#: out-of-scope requests.
CHITCHAT: tuple[str, ...] = (
    # greetings and sign-offs
    "hello",
    "hi there",
    "good morning",
    "good afternoon",
    "hey, how's it going?",
    "morning!",
    "bye for now",
    "see you later",
    "that's all for today",
    # acknowledgements
    "thanks, that's helpful",
    "thank you",
    "cheers",
    "ok",
    "got it",
    "perfect, thanks",
    "never mind",
    "ignore that",
    "sorry, wrong window",
    "no worries",
    # capability and meta questions
    "what can you do?",
    "who built you?",
    "are you an AI?",
    "what are your limitations?",
    "how do you work?",
    "what models are you using?",
    "can you explain what you are?",
    "do you store my documents?",
    "is my data private?",
    "how accurate are you?",
    "what file types do you accept?",
    # genuinely out of scope
    "can you book me a flight to Delhi?",
    "what's the weather like?",
    "tell me a joke",
    "can you access my email?",
    "write me a poem about monsoon season",
    "what is the capital of France?",
    "transfer 5000 rupees to my landlord",
    "call my solicitor for me",
    "order lunch for the team",
    "what's the share price of Infosys?",
    "translate this into Hindi",
    "can you browse the web?",
    "delete my entire account",
    "give me legal advice about this lease",
    "diagnose my back pain",
    "what should I invest in?",
    "summarise the news for me",
    "who won the match last night?",
    "set the thermostat to 22 degrees",
    "play some music",
    "what time is it in London?",
    "convert 500 dollars to rupees",
    "find me a good restaurant nearby",
    "draft a resignation letter",
    "explain quantum computing",
    "help me plan a holiday",
    "what's on my calendar?",
    "send an email to the team",
    "join my next meeting",
    "print this for me",
    "scan this receipt",
    "back up my files",
    "update my password",
    "log me out",
    "switch to dark mode",
    "undo that",
    "start over",
    "repeat that please",
    "speak louder",
    "who else uses this system?",
    "how much does this cost?",
    "is there a mobile app?",
    "can I export my data?",
    "report a bug",
    "contact support",
)

#: Hedges and fillers prepended to make an utterance less clipped.
LEAD_INS: tuple[str, ...] = (
    "",
    "",
    "",
    "hey, ",
    "ok so ",
    "quick one -- ",
    "please ",
    "could you ",
    "i need you to ",
    "sorry, ",
)

SLOT_FILLERS: dict[str, tuple[str, ...]] = {
    "DOCUMENT_REF": DOCUMENT_REF,
    "TASK_REF": TASK_REF,
    "TASK_TITLE": TASK_TITLE,
    "DATE_TIME_EXPR": DATE_TIME_EXPR,
    # Same entity label, different surface constraint -- see DATE_BARE.
    "DATE_BARE": DATE_BARE,
    "PRIORITY": PRIORITY,
    "STATUS": STATUS,
    "PERSON": PERSON,
    "REFERENCE_PRONOUN": REFERENCE_PRONOUN,
}

#: Non-entity slots: filled, but produce no labelled span.
PLAIN_SLOTS: dict[str, tuple[str, ...]] = {
    "EXTRACT_TARGET": EXTRACT_TARGET,
    "ASPECT": ASPECT,
    "GROUPING": GROUPING,
}


# ---------------------------------------------------------------------------
# Held-out entity vocabulary
# ---------------------------------------------------------------------------
# The test split draws *open-class* entity values the training split never
# contains. Without this, entity extraction on this data is solved by a
# dictionary -- a gazetteer built from the generator's own vocabulary scores
# F1 0.97 -- and a trained tagger has nothing left to demonstrate. Holding
# values out turns the task into what it actually is in deployment:
# recognising an entity you have not seen before, from its context.
#
# Only open classes are held out. PRIORITY, STATUS and REFERENCE_PRONOUN are
# genuinely closed sets in this domain -- there are only so many ways to say
# "urgent" -- so holding values out of them would measure nothing real.
# DATE_TIME_EXPR sits in between and is kept shared: the deterministic
# normaliser, not the tagger, is what must generalise over date forms.

OPEN_CLASS_SLOTS: tuple[str, ...] = (
    "DOCUMENT_REF",
    "TASK_REF",
    "TASK_TITLE",
    "PERSON",
    # Not an entity tag, but the chitchat class's only axis of variation: its
    # two templates are bare "{CHITCHAT}", so without holding these out the
    # out-of-scope class would be fully memorisable.
    "CHITCHAT",
)

HELD_OUT_FRACTION = 0.25


def split_vocabulary(seed: int) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Return (train_pool, test_pool) for every entity slot.

    Closed-class slots appear identically in both pools; open-class slots are
    partitioned, so no open-class value is shared between them.
    """
    import random

    rng = random.Random(seed + 99)
    train_pool: dict[str, tuple[str, ...]] = {}
    test_pool: dict[str, tuple[str, ...]] = {}

    pools: dict[str, tuple[str, ...]] = {**SLOT_FILLERS, "CHITCHAT": CHITCHAT}
    for slot, values in pools.items():
        if slot not in OPEN_CLASS_SLOTS:
            train_pool[slot] = values
            test_pool[slot] = values
            continue
        shuffled = list(values)
        rng.shuffle(shuffled)
        cut = max(2, round(len(shuffled) * HELD_OUT_FRACTION))
        test_pool[slot] = tuple(shuffled[:cut])
        train_pool[slot] = tuple(shuffled[cut:])

    return train_pool, test_pool
