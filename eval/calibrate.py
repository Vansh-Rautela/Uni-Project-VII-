"""Measure where the evidence-sufficiency threshold should sit.

Lifecycle role: makes the threshold in ``RagSettings`` a measured number
rather than a guess (Section 7: "tune it on validation queries").

Embedding models differ enormously in their absolute similarity floor.
bge-small scores unrelated text around 0.40, so a threshold of 0.35 can never
decline anything -- which is how an inert hallucination control looks from the
outside: it simply never fires.

Run with ``make calibrate``. This is a *calibration* over a handful of probe
queries, not a tuned threshold over a validation set; Phase 4 does that and
reports the sweep.
"""

from __future__ import annotations

import argparse
import asyncio

from app.core.embedder import build_embedder

CORPUS = [
    "The term of this lease begins on 1 March 2026 and continues for 24 months.",
    "Rent of 45,000 is payable monthly in advance on the first day of each month.",
    "The tenant must deliver a compliance report to the landlord. "
    "The compliance report is due on the 14th of each quarter.",
    "Either party may terminate this agreement with 60 days written notice.",
]

RELATED = [
    "When is the compliance report due in the lease?",
    "rent amount in the lease",
    "lease term length",
    "how much notice is needed to terminate",
]

#: Topically unrelated. The easy case: nothing in common with the corpus.
UNRELATED = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "Who won the 2019 cricket world cup?",
    "Explain quantum entanglement.",
    "What is my flight number?",
]

#: The hard case, and the one that matters: questions *about the document*
#: whose answer is not in it. These share the document's vocabulary, so their
#: similarity is driven by the reference rather than by the answer. A
#: threshold calibrated only against UNRELATED looks far better than it is.
UNANSWERABLE = [
    "What does the lease say about keeping pets on the premises?",
    "What does the lease say about the fire escape inspection schedule?",
    "Does the lease mention bicycle storage?",
    "What does the lease say about parking permits?",
    "Is subletting covered in the lease?",
]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def main_async(spec: str) -> int:
    embedder = build_embedder(spec)
    chunks = await embedder.embed(CORPUS)

    async def best(query: str) -> float:
        vector = await embedder.embed_one(query)
        return max(dot(vector, c) for c in chunks)

    related = {q: await best(q) for q in RELATED}
    unrelated = {q: await best(q) for q in UNRELATED}
    unanswerable = {q: await best(q) for q in UNANSWERABLE}

    print(f"embedder: {embedder.name} ({embedder.dim}-d)\n")
    for label, group in (
        ("ANSWERABLE  ", related),
        ("UNRELATED   ", unrelated),
        ("UNANSWERABLE", unanswerable),
    ):
        for query, score in sorted(group.items(), key=lambda kv: -kv[1]):
            print(f"  {label}  {score:.3f}  {query}")
        print()

    lo_answerable = min(related.values())
    hi_unrelated = max(unrelated.values())
    hi_unanswerable = max(unanswerable.values())

    print(f"answerable   min {lo_answerable:.3f}")
    print(f"unrelated    max {hi_unrelated:.3f}   (easy case)")
    print(f"unanswerable max {hi_unanswerable:.3f}   (hard case: on-document, not in it)")
    print()
    easy_gap = lo_answerable - hi_unrelated
    hard_gap = lo_answerable - hi_unanswerable
    print(f"separation vs unrelated   {easy_gap:+.3f}")
    print(f"separation vs unanswerable {hard_gap:+.3f}")

    if easy_gap <= 0:
        print("\nNo separation at all: this embedder cannot support a threshold.")
        return 1

    print(f"\nsuggested sufficiency_min_similarity = {(lo_answerable + hi_unrelated) / 2:.2f}")
    print("(midpoint of the easy gap; a handful of probes, not a tuned validation set)")

    if hard_gap <= 0:
        print()
        print("WARNING: no threshold separates answerable from on-document-but-")
        print("unanswerable questions. Similarity is driven by the document")
        print("reference, not by whether the answer is present. A similarity")
        print("threshold alone cannot catch this class; it needs the LLM")
        print("sufficiency judgement as a second signal (phase 4).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default="sentence-transformers:BAAI/bge-small-en-v1.5")
    return asyncio.run(main_async(parser.parse_args().embedder))


if __name__ == "__main__":
    raise SystemExit(main())
