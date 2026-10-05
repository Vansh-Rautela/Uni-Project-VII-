"""Dataset statistics, and the frozen-test-set checksum.

Lifecycle role: every number in `nlp/DATASET_CARD.md` is printed by this
script, so the card can be re-derived rather than trusted. ``--lock`` writes
the test split's checksum; ``--check`` fails if it has changed, which is how
"the test set is frozen and never used for tuning" becomes enforceable rather
than aspirational.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from nlp.data.generate import read_jsonl
from nlp.schema import ENTITIES, INTENTS

DATA_DIR = Path(__file__).resolve().parent
LOCK_PATH = DATA_DIR / "test.lock"
SPLITS = ("train", "val", "test")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_checksums() -> dict[str, str]:
    return {
        name: checksum(DATA_DIR / name / "test.jsonl")
        for name in ("single_turn", "multi_turn", "ambiguity")
        if (DATA_DIR / name / "test.jsonl").exists()
    }


def write_lock() -> None:
    LOCK_PATH.write_text(json.dumps(test_checksums(), indent=2) + "\n", encoding="utf-8")


def check_lock() -> bool:
    if not LOCK_PATH.exists():
        print("no test.lock -- run `make nlp-data` to create one")
        return False
    locked = json.loads(LOCK_PATH.read_text())
    current = test_checksums()
    changed = [k for k in locked if locked[k] != current.get(k)]
    if changed:
        print(f"TEST SET CHANGED: {', '.join(changed)}")
        print("The test split is frozen. If this was intentional, re-lock explicitly.")
        return False
    print(f"test set unchanged ({len(locked)} files locked)")
    return True


def report() -> None:
    single = {name: read_jsonl(DATA_DIR / "single_turn" / f"{name}.jsonl") for name in SPLITS}
    every = [e for split in single.values() for e in split]

    print("## Single-turn\n")
    print(f"{'intent':<24} {'train':>6} {'val':>5} {'test':>5} {'total':>6}")
    counts = {name: Counter(e.intent for e in split) for name, split in single.items()}
    for intent in INTENTS:
        row = [counts[name][intent] for name in SPLITS]
        print(f"{intent:<24} {row[0]:>6} {row[1]:>5} {row[2]:>5} {sum(row):>6}")
    totals = [len(single[name]) for name in SPLITS]
    print(f"{'TOTAL':<24} {totals[0]:>6} {totals[1]:>5} {totals[2]:>5} {sum(totals):>6}")

    print("\n## Entity spans\n")
    spans = Counter(s.label for e in every for s in e.spans)
    for label in ENTITIES:
        print(f"{label:<22} {spans[label]:>5}")
    print(f"{'TOTAL':<22} {sum(spans.values()):>5}")

    print("\n## Composition\n")
    styles = Counter(e.style for e in every)
    sources = Counter(e.source for e in every)
    print(f"styles            {dict(styles)}")
    print(f"sources           {dict(sources)}")
    print(f"multi-step        {sum(1 for e in every if e.is_multi_step)}")
    print(f"mean length       {sum(len(e.text) for e in every) / len(every):.1f} chars")
    print(f"mean spans/example {sum(len(e.spans) for e in every) / len(every):.2f}")

    for name, label in (("multi_turn", "Multi-turn"), ("ambiguity", "Ambiguity")):
        rows = {
            split: [json.loads(line) for line in (DATA_DIR / name / f"{split}.jsonl").open()]
            for split in SPLITS
        }
        flat = [r for split in rows.values() for r in split]
        print(f"\n## {label}\n")
        print("  " + "  ".join(f"{s}={len(rows[s])}" for s in SPLITS) + f"  total={len(flat)}")
        if name == "multi_turn":
            print(f"  reference kinds: {dict(Counter(r['reference']['kind'] for r in flat))}")
        else:
            print(
                f"  ambiguous={sum(1 for r in flat if r['ambiguous'])} "
                f"clear={sum(1 for r in flat if not r['ambiguous'])}"
            )
            print(f"  unresolved reference: {sum(1 for r in flat if r['unresolved_reference'])}")
            print(f"  missing slots:        {sum(1 for r in flat if r['missing_slots'])}")

    print("\n## Frozen test checksums\n")
    for name, digest in test_checksums().items():
        print(f"  {name:<14} {digest[:16]}…")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="write test.lock")
    parser.add_argument("--check", action="store_true", help="fail if the test set changed")
    args = parser.parse_args()
    if args.check:
        return 0 if check_lock() else 1
    report()
    if args.lock:
        write_lock()
        print(f"\nwrote {LOCK_PATH.relative_to(DATA_DIR.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
