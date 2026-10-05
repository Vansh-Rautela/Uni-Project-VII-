"""Utterance templates, one group per intent.

Lifecycle role: the generator's grammar. Templates carry their slots in
braces; an entity slot yields a labelled span at exactly the characters it
filled, which is why template generation gives more reliable entity labels
than asking a model to annotate free text.

Style is tracked per template (``formal`` / ``neutral`` / ``casual`` /
``terse``) so the dataset card can report the mix, and so accuracy can be
broken down by style in the error analysis -- a classifier that only works on
well-formed requests is a classifier that will fail on real users.
"""

from __future__ import annotations

from dataclasses import dataclass

from nlp.schema import Intent


@dataclass(frozen=True)
class Template:
    intent: Intent
    text: str
    style: str = "neutral"
    is_multi_step: bool = False
    sub_intents: tuple[Intent, ...] = ()


T = Template

TEMPLATES: tuple[Template, ...] = (
    # --- ask_document_question ------------------------------------------
    T(Intent.ASK_DOCUMENT_QUESTION, "What does {DOCUMENT_REF} say about {ASPECT}?"),
    T(Intent.ASK_DOCUMENT_QUESTION, "Does {DOCUMENT_REF} cover {ASPECT}?"),
    T(Intent.ASK_DOCUMENT_QUESTION, "In {DOCUMENT_REF}, how are {ASPECT} handled?", "formal"),
    T(Intent.ASK_DOCUMENT_QUESTION, "Can you explain the {ASPECT} in {DOCUMENT_REF}?"),
    T(Intent.ASK_DOCUMENT_QUESTION, "whats in {DOCUMENT_REF} about {ASPECT}", "casual"),
    T(Intent.ASK_DOCUMENT_QUESTION, "Is {PERSON} mentioned in {DOCUMENT_REF}?"),
    T(
        Intent.ASK_DOCUMENT_QUESTION,
        "Who is responsible for {ASPECT} under {DOCUMENT_REF}?",
        "formal",
    ),
    T(Intent.ASK_DOCUMENT_QUESTION, "any mention of {ASPECT} in {DOCUMENT_REF}?", "casual"),
    T(Intent.ASK_DOCUMENT_QUESTION, "{DOCUMENT_REF} -- what does it say about {ASPECT}?", "terse"),
    T(Intent.ASK_DOCUMENT_QUESTION, "I want to understand {ASPECT} in {DOCUMENT_REF}."),
    T(Intent.ASK_DOCUMENT_QUESTION, "Does {PERSON} have any obligations in {DOCUMENT_REF}?"),
    T(Intent.ASK_DOCUMENT_QUESTION, "What are the {ASPECT} according to {DOCUMENT_REF}?", "formal"),
    # --- extract_information ---------------------------------------------
    T(Intent.EXTRACT_INFORMATION, "What is {EXTRACT_TARGET} in {DOCUMENT_REF}?"),
    T(Intent.EXTRACT_INFORMATION, "Find {EXTRACT_TARGET} in {DOCUMENT_REF}."),
    T(Intent.EXTRACT_INFORMATION, "When is {EXTRACT_TARGET} in {DOCUMENT_REF}?"),
    T(Intent.EXTRACT_INFORMATION, "Pull out {EXTRACT_TARGET} from {DOCUMENT_REF}.", "terse"),
    T(Intent.EXTRACT_INFORMATION, "get me {EXTRACT_TARGET} from {DOCUMENT_REF}", "casual"),
    T(
        Intent.EXTRACT_INFORMATION,
        "Please extract {EXTRACT_TARGET} stated in {DOCUMENT_REF}.",
        "formal",
    ),
    T(Intent.EXTRACT_INFORMATION, "I need {EXTRACT_TARGET} from {DOCUMENT_REF}."),
    T(Intent.EXTRACT_INFORMATION, "{EXTRACT_TARGET} in {DOCUMENT_REF}?", "terse"),
    T(Intent.EXTRACT_INFORMATION, "What date is {EXTRACT_TARGET} in {DOCUMENT_REF}?"),
    T(
        Intent.EXTRACT_INFORMATION,
        "Tell me {EXTRACT_TARGET} that {DOCUMENT_REF} sets out.",
        "formal",
    ),
    T(Intent.EXTRACT_INFORMATION, "Is {EXTRACT_TARGET} in {DOCUMENT_REF} before {DATE_BARE}?"),
    T(Intent.EXTRACT_INFORMATION, "Who signed {DOCUMENT_REF}, and when?"),
    # --- summarise ---------------------------------------------------------
    T(Intent.SUMMARISE, "Summarise {DOCUMENT_REF}."),
    T(Intent.SUMMARISE, "Give me a summary of {DOCUMENT_REF}."),
    T(Intent.SUMMARISE, "Can you summarise the {ASPECT} section of {DOCUMENT_REF}?"),
    T(Intent.SUMMARISE, "tldr on {DOCUMENT_REF}", "casual"),
    T(Intent.SUMMARISE, "Short overview of {DOCUMENT_REF} please.", "terse"),
    T(Intent.SUMMARISE, "I would appreciate a concise summary of {DOCUMENT_REF}.", "formal"),
    T(Intent.SUMMARISE, "What are the key points in {DOCUMENT_REF}?"),
    T(Intent.SUMMARISE, "Summarise what {DOCUMENT_REF} says about {ASPECT}."),
    T(Intent.SUMMARISE, "sum up {DOCUMENT_REF} for me", "casual"),
    T(Intent.SUMMARISE, "Brief me on {DOCUMENT_REF}.", "terse"),
    # --- compare_documents -------------------------------------------------
    T(Intent.COMPARE_DOCUMENTS, "Compare {DOCUMENT_REF} and {DOCUMENT_REF}."),
    T(Intent.COMPARE_DOCUMENTS, "What's different between {DOCUMENT_REF} and {DOCUMENT_REF}?"),
    T(Intent.COMPARE_DOCUMENTS, "How do {DOCUMENT_REF} and {DOCUMENT_REF} differ on {ASPECT}?"),
    T(Intent.COMPARE_DOCUMENTS, "diff {DOCUMENT_REF} vs {DOCUMENT_REF}", "casual"),
    T(
        Intent.COMPARE_DOCUMENTS,
        "Please contrast the {ASPECT} in {DOCUMENT_REF} with {DOCUMENT_REF}.",
        "formal",
    ),
    T(Intent.COMPARE_DOCUMENTS, "Which is stricter on {ASPECT}, {DOCUMENT_REF} or {DOCUMENT_REF}?"),
    T(Intent.COMPARE_DOCUMENTS, "Side by side: {DOCUMENT_REF} and {DOCUMENT_REF}.", "terse"),
    T(Intent.COMPARE_DOCUMENTS, "Are the {ASPECT} the same in {DOCUMENT_REF} and {DOCUMENT_REF}?"),
    # --- create_task -------------------------------------------------------
    T(Intent.CREATE_TASK, "Create a task to {TASK_TITLE}."),
    T(Intent.CREATE_TASK, "Add a task to {TASK_TITLE} by {DATE_BARE}."),
    T(Intent.CREATE_TASK, "Add {TASK_TITLE} to my list.", "terse"),
    T(Intent.CREATE_TASK, "I need to {TASK_TITLE} by {DATE_BARE} -- add that."),
    T(Intent.CREATE_TASK, "Make a {PRIORITY} task to {TASK_TITLE}."),
    T(Intent.CREATE_TASK, "new task: {TASK_TITLE}, due {DATE_BARE}", "casual"),
    T(Intent.CREATE_TASK, "Please create a task to {TASK_TITLE} and mark it {PRIORITY}.", "formal"),
    T(Intent.CREATE_TASK, "todo: {TASK_TITLE}", "casual"),
    T(Intent.CREATE_TASK, "Add a task for {PERSON} to {TASK_TITLE}."),
    T(Intent.CREATE_TASK, "Can you add {TASK_TITLE} as a {PRIORITY} item for {DATE_BARE}?"),
    T(Intent.CREATE_TASK, "Put {TASK_TITLE} on the list for {DATE_BARE}."),
    T(Intent.CREATE_TASK, "I should {TASK_TITLE} before {DATE_BARE}, make a task."),
    # --- update_task -------------------------------------------------------
    T(Intent.UPDATE_TASK, "Mark {TASK_REF} as {STATUS}."),
    T(Intent.UPDATE_TASK, "Change {TASK_REF} to {PRIORITY}."),
    T(Intent.UPDATE_TASK, "Move {TASK_REF} to {DATE_BARE}."),
    T(Intent.UPDATE_TASK, "{TASK_REF} is {STATUS} now.", "terse"),
    T(Intent.UPDATE_TASK, "set {TASK_REF} to {STATUS}", "casual"),
    T(
        Intent.UPDATE_TASK,
        "Please update {TASK_REF} to {PRIORITY} and push it to {DATE_BARE}.",
        "formal",
    ),
    T(Intent.UPDATE_TASK, "Reschedule {TASK_REF} for {DATE_BARE}."),
    T(Intent.UPDATE_TASK, "Can you mark {TASK_REF} {STATUS}?"),
    T(Intent.UPDATE_TASK, "Bump {TASK_REF} to {PRIORITY}.", "casual"),
    T(Intent.UPDATE_TASK, "Reassign {TASK_REF} to {PERSON}."),
    # --- list_tasks --------------------------------------------------------
    T(Intent.LIST_TASKS, "Show me my tasks."),
    T(Intent.LIST_TASKS, "What's on my list?"),
    T(Intent.LIST_TASKS, "List my {STATUS} tasks."),
    T(Intent.LIST_TASKS, "What do I have due {DATE_BARE}?"),
    T(Intent.LIST_TASKS, "Show the {PRIORITY} ones."),
    T(Intent.LIST_TASKS, "tasks?", "terse"),
    T(Intent.LIST_TASKS, "Could you list everything that is {STATUS}?", "formal"),
    T(Intent.LIST_TASKS, "whats left to do", "casual"),
    T(Intent.LIST_TASKS, "Anything due before {DATE_BARE}?"),
    T(Intent.LIST_TASKS, "Show tasks assigned to {PERSON}."),
    # --- set_reminder ------------------------------------------------------
    T(Intent.SET_REMINDER, "Remind me about {TASK_REF} {DATE_TIME_EXPR}."),
    T(Intent.SET_REMINDER, "Set a reminder for {TASK_REF} on {DATE_BARE}."),
    T(Intent.SET_REMINDER, "Ping me {DATE_TIME_EXPR} about {TASK_REF}.", "casual"),
    T(Intent.SET_REMINDER, "Can you remind me to check {TASK_REF} {DATE_TIME_EXPR}?"),
    T(Intent.SET_REMINDER, "reminder: {TASK_REF}, {DATE_TIME_EXPR}", "casual"),
    T(Intent.SET_REMINDER, "Please set a reminder on {TASK_REF} for {DATE_BARE}.", "formal"),
    T(Intent.SET_REMINDER, "Nudge me about {TASK_REF} {DATE_TIME_EXPR}.", "terse"),
    T(Intent.SET_REMINDER, "I want a reminder {DATE_TIME_EXPR} for {TASK_REF}."),
    # --- analyse_tasks -----------------------------------------------------
    T(Intent.ANALYSE_TASKS, "How many tasks are {STATUS}?"),
    T(Intent.ANALYSE_TASKS, "How many {PRIORITY} tasks do I have?"),
    T(Intent.ANALYSE_TASKS, "Give me a breakdown of my tasks by status."),
    T(Intent.ANALYSE_TASKS, "What proportion of my tasks are {STATUS}?", "formal"),
    T(Intent.ANALYSE_TASKS, "count of {STATUS} tasks", "terse"),
    T(Intent.ANALYSE_TASKS, "How many things are due before {DATE_BARE}?"),
    T(Intent.ANALYSE_TASKS, "stats on my tasks", "casual"),
    T(Intent.ANALYSE_TASKS, "How is my workload split by priority?"),
    T(Intent.LIST_TASKS, "Which tasks are {STATUS}?"),
    T(Intent.LIST_TASKS, "Show me everything due by {DATE_BARE}."),
    T(Intent.LIST_TASKS, "What is {STATUS} and due {DATE_BARE}?"),
    T(Intent.LIST_TASKS, "List the {PRIORITY} tasks that are {STATUS}."),
    T(Intent.LIST_TASKS, "Do I have anything {STATUS} for {PERSON}?"),
    T(Intent.LIST_TASKS, "Pull up my {PRIORITY} items.", "terse"),
    T(Intent.LIST_TASKS, "show {STATUS} stuff due {DATE_BARE}", "casual"),
    T(Intent.LIST_TASKS, "Kindly list every task marked {STATUS}.", "formal"),
    T(Intent.LIST_TASKS, "What have I got on for {DATE_BARE}?", "casual"),
    T(Intent.LIST_TASKS, "Everything {PRIORITY} please.", "terse"),
    T(Intent.LIST_TASKS, "Tasks linked to {DOCUMENT_REF}?"),
    T(Intent.LIST_TASKS, "What is still {STATUS} from before {DATE_BARE}?"),
    T(Intent.ANALYSE_TASKS, "Break my tasks down by {GROUPING}."),
    T(Intent.ANALYSE_TASKS, "How many tasks are {STATUS} by {GROUPING}?"),
    T(Intent.ANALYSE_TASKS, "What's my task count by {GROUPING}?"),
    T(Intent.ANALYSE_TASKS, "How many {PRIORITY} tasks are {STATUS}?"),
    T(Intent.ANALYSE_TASKS, "Show the distribution of tasks across {GROUPING}.", "formal"),
    T(Intent.ANALYSE_TASKS, "count by {GROUPING}", "terse"),
    T(Intent.ANALYSE_TASKS, "How many did I finish before {DATE_BARE}?"),
    T(Intent.ANALYSE_TASKS, "Average tasks per {GROUPING}?", "terse"),
    T(Intent.ANALYSE_TASKS, "how many {STATUS} ones", "casual"),
    T(Intent.ANALYSE_TASKS, "Is my {PRIORITY} workload going up or down?"),
    T(Intent.ANALYSE_TASKS, "Summarise my task statistics by {GROUPING}.", "formal"),
    T(Intent.ANALYSE_TASKS, "How many tasks came from {DOCUMENT_REF}?"),
    T(Intent.ANALYSE_TASKS, "What share of my tasks are {PRIORITY}?"),
    T(Intent.ANALYSE_TASKS, "Count what's due before {DATE_BARE} by {GROUPING}."),
    # --- chitchat_or_other -------------------------------------------------
    T(Intent.CHITCHAT_OR_OTHER, "{CHITCHAT}", "casual"),
    T(Intent.CHITCHAT_OR_OTHER, "{CHITCHAT}", "neutral"),
    # --- utterances carrying a reference ------------------------------------
    # Without these the single-turn data contains no REFERENCE_PRONOUN span at
    # all, and a tagger trained on it could never predict the tag. These are
    # single turns in their own right; whether the reference *resolves* is a
    # separate question, measured by the multi-turn and ambiguity sets.
    T(Intent.SET_REMINDER, "Remind me about {REFERENCE_PRONOUN} {DATE_TIME_EXPR}."),
    T(Intent.SET_REMINDER, "Set a reminder for {REFERENCE_PRONOUN} on {DATE_BARE}."),
    T(Intent.SET_REMINDER, "ping me about {REFERENCE_PRONOUN} {DATE_TIME_EXPR}", "casual"),
    T(Intent.UPDATE_TASK, "Mark {REFERENCE_PRONOUN} as {STATUS}."),
    T(Intent.UPDATE_TASK, "Change {REFERENCE_PRONOUN} to {PRIORITY}."),
    T(Intent.UPDATE_TASK, "Move {REFERENCE_PRONOUN} to {DATE_BARE}."),
    T(Intent.UPDATE_TASK, "push {REFERENCE_PRONOUN} to {DATE_BARE}", "casual"),
    T(Intent.SUMMARISE, "Summarise {REFERENCE_PRONOUN}.", "terse"),
    T(Intent.SUMMARISE, "Give me a summary of {REFERENCE_PRONOUN}."),
    T(Intent.ASK_DOCUMENT_QUESTION, "What does {REFERENCE_PRONOUN} say about {ASPECT}?"),
    T(Intent.ASK_DOCUMENT_QUESTION, "Does {REFERENCE_PRONOUN} mention {ASPECT}?"),
    T(Intent.EXTRACT_INFORMATION, "What is {EXTRACT_TARGET} in {REFERENCE_PRONOUN}?"),
    T(Intent.EXTRACT_INFORMATION, "Pull {EXTRACT_TARGET} out of {REFERENCE_PRONOUN}.", "terse"),
    T(Intent.CREATE_TASK, "Add a task for {REFERENCE_PRONOUN}."),
    T(Intent.COMPARE_DOCUMENTS, "Compare {DOCUMENT_REF} with {REFERENCE_PRONOUN}."),
    T(Intent.LIST_TASKS, "Show me {REFERENCE_PRONOUN}.", "terse"),
    # --- multi-step: structurally flagged, labelled by its leading intent ---
    T(
        Intent.EXTRACT_INFORMATION,
        "Find {EXTRACT_TARGET} in {DOCUMENT_REF} and add a task to {TASK_TITLE}.",
        is_multi_step=True,
        sub_intents=(Intent.EXTRACT_INFORMATION, Intent.CREATE_TASK),
    ),
    T(
        Intent.EXTRACT_INFORMATION,
        "Check {EXTRACT_TARGET} in {DOCUMENT_REF}, then remind me {DATE_TIME_EXPR}.",
        is_multi_step=True,
        sub_intents=(Intent.EXTRACT_INFORMATION, Intent.SET_REMINDER),
    ),
    T(
        Intent.SUMMARISE,
        "Summarise {DOCUMENT_REF} and create a task to {TASK_TITLE}.",
        is_multi_step=True,
        sub_intents=(Intent.SUMMARISE, Intent.CREATE_TASK),
    ),
    T(
        Intent.CREATE_TASK,
        "Add a task to {TASK_TITLE} and set a reminder for {DATE_BARE}.",
        is_multi_step=True,
        sub_intents=(Intent.CREATE_TASK, Intent.SET_REMINDER),
    ),
    T(
        Intent.COMPARE_DOCUMENTS,
        "Compare {DOCUMENT_REF} with {DOCUMENT_REF} and summarise the differences.",
        is_multi_step=True,
        sub_intents=(Intent.COMPARE_DOCUMENTS, Intent.SUMMARISE),
    ),
    T(
        Intent.EXTRACT_INFORMATION,
        "Get {EXTRACT_TARGET} from {DOCUMENT_REF} and mark {TASK_REF} as {STATUS}.",
        is_multi_step=True,
        sub_intents=(Intent.EXTRACT_INFORMATION, Intent.UPDATE_TASK),
    ),
)


def templates_by_intent() -> dict[Intent, list[Template]]:
    grouped: dict[Intent, list[Template]] = {intent: [] for intent in Intent}
    for template in TEMPLATES:
        grouped[template.intent].append(template)
    return grouped


#: Share of each intent's templates reserved for the test split.
HELD_OUT_TEMPLATE_FRACTION = 0.25

#: An intent with fewer than this many templates cannot be split without
#: leaving the test split with no way to express it; those share their
#: templates and rely on held-out *vocabulary* for generalisation instead.
MIN_TEMPLATES_TO_SPLIT = 4


def split_templates(seed: int) -> tuple[list[Template], list[Template], list[str]]:
    """Partition templates into (train, test, intents that could not be split).

    The test split is generated from templates the training split never uses,
    so intent classification measures generalisation to unseen phrasings
    rather than template recognition. Without this, TF-IDF reaches 0.97 by
    memorising template shapes and a fine-tuned model has nothing to improve
    on -- which would make the project's central comparison vacuous.
    """
    import random

    rng = random.Random(seed + 313)
    grouped = templates_by_intent()
    train: list[Template] = []
    test: list[Template] = []
    shared: list[str] = []

    for intent, templates in grouped.items():
        if len(templates) < MIN_TEMPLATES_TO_SPLIT:
            train.extend(templates)
            test.extend(templates)
            shared.append(intent.value)
            continue
        shuffled = list(templates)
        rng.shuffle(shuffled)
        cut = max(1, round(len(shuffled) * HELD_OUT_TEMPLATE_FRACTION))
        test.extend(shuffled[:cut])
        train.extend(shuffled[cut:])

    return train, test, shared
