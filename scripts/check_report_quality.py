#!/usr/bin/env python3
"""Quantitative quality, plagiarism-similarity, and AI-pattern audit for the Minor Project report.

Evaluates a generated PDF report against:
1. Page count, blank-page, and front-matter/TOC integrity checks.
2. N-gram / shingle and sentence-level overlap against all existing repository
   reports, synopsis, and markdown documentation (Turnitin similarity proxy).
3. Prose stylometry and AI-pattern indicators (sentence-length burstiness,
   paragraph variance, MATTR lexical diversity, banned LLM vocabulary/transitions,
   em-dash density, rhetorical contrast templates, bold-lead-in bullet ratio,
   sentence-opener concentration).
4. Factual consistency against committed ``eval/results/*.json`` artifacts.

Usage:
    uv run python scripts/check_report_quality.py <path-to-report.pdf> [--json-out PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AI_BUZZWORDS = (
    "delve",
    "delves",
    "delving",
    "underscore",
    "underscores",
    "underscoring",
    "paramount",
    "pivotal",
    "seamless",
    "seamlessly",
    "leverage",
    "leverages",
    "leveraging",
    "robust",
    "robustness",
    "holistic",
    "paradigm",
    "intricate",
    "tapestry",
    "multifaceted",
    "landscape",
    "foster",
    "fosters",
    "harnessing",
    "testament",
    "noteworthy",
    "groundbreaking",
    "cutting-edge",
    "state-of-the-art",
    "revolutionize",
    "streamline",
    "streamlines",
    "synergy",
    "ecosystem",
    "meticulously",
    "embark",
    "spearhead",
)

AI_TRANSITIONS = (
    "furthermore",
    "moreover",
    "additionally",
    "consequently",
    "in conclusion",
    "to summarize",
    "to summarise",
    "it is worth noting",
    "it should be noted",
    "needless to say",
    "serves as a",
    "bridges the gap",
    "paving the way",
    "paves the way",
    "at its core",
    "first and foremost",
    "a key takeaway",
    "plays a crucial role",
    "in today's",
    "in the realm of",
)


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    raw = subprocess.check_output(
        ["pdftotext", str(pdf_path), "-"], text=True, errors="ignore"
    )
    pages = raw.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def normalise_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def shingles(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def split_body_section(full_text: str) -> str:
    """Extract Chapters 1 through 7 + Appendix prose (exclude cover, cert, TOC, refs)."""
    start_m = re.search(r"(?:CHAPTER\s+1\b|^1\s+Introduction\b)", full_text, re.I | re.M)
    tail = full_text[start_m.end() :] if start_m else full_text
    end_m = re.search(r"(?:CHAPTER\s+8\b|^\s*References\s*$)", tail, re.I | re.M)
    start = start_m.start() if start_m else 0
    if start_m and end_m:
        end = start_m.end() + end_m.start()
    elif end_m:
        end = end_m.start()
    else:
        end = len(full_text)
    body = full_text[start:end]
    app_m = re.search(r"APPENDIX\s+A\b", full_text, re.I)
    if app_m:
        body += "\n" + full_text[app_m.start() :]
    return body


def extract_prose_paragraphs(text: str) -> list[str]:
    """Filter out page numbers, short table cells, captions, and headings to isolate prose."""
    # Rejoin wrapped lines within paragraphs based on blank lines or sentence flow
    lines = [ln.strip() for ln in text.splitlines()]
    paras: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        joined = " ".join(buf)
        joined = re.sub(r"\s+", " ", joined).strip()
        buf.clear()
        if not joined:
            return
        # Skip pure page numbers, headings, captions, figure/table rows
        if re.fullmatch(r"[ivxlcdm0-9]+", joined, re.I):
            return
        if re.match(r"^(CHAPTER|APPENDIX|TABLE|FIGURE|Algorithm)\s+\d", joined, re.I):
            return
        if len(joined.split()) < 10:
            return
        # Must contain terminal punctuation like a prose paragraph
        if not re.search(r"[.!?][\"”\)\]]*$", joined):
            return
        paras.append(joined)

    for ln in lines:
        if not ln:
            flush()
            continue
        if re.fullmatch(r"\d{1,3}", ln):
            flush()
            continue
        if re.match(r"^(CHAPTER\s+\d+|APPENDIX\s+[A-Z]|\d+\.\d+(\.\d+)?\s+[A-Z])", ln):
            flush()
            continue
        if re.match(r"^(Table|Figure)\s+\d+\.\d+:", ln):
            flush()
            continue
        buf.append(ln)
    flush()
    return paras


def extract_sentences(prose_paragraphs: list[str]) -> list[str]:
    sents: list[str] = []
    for para in prose_paragraphs:
        # Protect common abbreviations before splitting
        clean = re.sub(r"\b(e\.g|i\.e|et al|vs|Fig|No|Eq|Dr|Ms|Mr|Prof|B\.Tech)\.", r"\1<DOT>", para)
        clean = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", clean)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", clean)
        for p in parts:
            s = p.replace("<DOT>", ".").strip()
            if len(normalise_words(s)) >= 3:
                sents.append(s)
    return sents


def mattr(words: list[str], window: int = 100) -> float:
    if len(words) < window:
        return len(set(words)) / max(1, len(words))
    ratios = [
        len(set(words[i : i + window])) / window
        for i in range(0, len(words) - window + 1, 10)
    ]
    return statistics.mean(ratios)


def load_reference_corpus(exclude_path: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    candidates = [
        ROOT / "Minor_Project_Final_Report.pdf",
        ROOT / "deliverables" / "Minor_Project_Final_Report.pdf",
        ROOT / "final-2 (1).pdf",
        ROOT / "README.md",
        ROOT / "nlp" / "DATASET_CARD.md",
    ] + sorted((ROOT / "docs").glob("*.md"))

    for path in candidates:
        if not path.exists() or path.resolve() == exclude_path.resolve():
            continue
        if path.suffix.lower() == ".pdf":
            txt = "\n".join(extract_pdf_pages(path))
            # Skip cover/cert/decl/refs if it's a full report so we focus on content overlap
            if "CHAPTER 1" in txt:
                txt = split_body_section(txt)
        else:
            txt = path.read_text(errors="ignore")
        if txt.strip():
            refs[str(path.relative_to(ROOT))] = txt
    return refs


def longest_common_ngram_len(words: list[str], ref_word_lists: list[list[str]], max_check: int = 20) -> tuple[int, str]:
    ref_sets = {}
    for k in range(6, max_check + 1):
        s: set[tuple[str, ...]] = set()
        for rw in ref_word_lists:
            s |= shingles(rw, k)
        ref_sets[k] = s
    best_k = 0
    best_sample = ""
    for k in range(max_check, 5, -1):
        target = shingles(words, k)
        hits = target & ref_sets[k]
        if hits:
            best_k = k
            best_sample = " ".join(next(iter(hits)))
            break
    return best_k, best_sample


def run_audit(pdf_path: Path) -> dict:
    pages = extract_pdf_pages(pdf_path)
    full_text = "\n".join(pages)
    blank_pages = [i + 1 for i, p in enumerate(pages) if not p.strip()]
    unresolved_toc = len(re.findall(r"\.\s+00\b", "\n".join(pages[:12])))

    body_text = split_body_section(full_text)
    prose_paras = extract_prose_paragraphs(body_text)
    sents = extract_sentences(prose_paras)
    sent_lens = [len(normalise_words(s)) for s in sents]
    body_words = normalise_words(" ".join(prose_paras))

    # Sentence statistics
    mean_sl = statistics.mean(sent_lens) if sent_lens else 0.0
    sd_sl = statistics.stdev(sent_lens) if len(sent_lens) > 1 else 0.0
    cv_sl = sd_sl / mean_sl if mean_sl else 0.0
    short_ratio = sum(1 for x in sent_lens if x <= 10) / max(1, len(sent_lens))
    long_ratio = sum(1 for x in sent_lens if x >= 26) / max(1, len(sent_lens))

    max_uniform_run = 0
    cur_run = 0
    for x in sent_lens:
        if 13 <= x <= 24:
            cur_run += 1
            max_uniform_run = max(max_uniform_run, cur_run)
        else:
            cur_run = 0

    para_sent_counts = [len(extract_sentences([p])) for p in prose_paras]
    para_sd = statistics.stdev(para_sent_counts) if len(para_sent_counts) > 1 else 0.0

    # AI pattern counts
    prose_joined = "\n".join(prose_paras)
    em_dashes = full_text.count("—")
    en_dashes_body = body_text.count("–")
    rather_than = len(re.findall(r"\brather than\b", body_text, re.I))
    not_only = len(re.findall(r"\bnot only\b", body_text, re.I))
    antithesis_semicolon = len(re.findall(r"\bnot\b[^.;\n]{3,55};\s*(?:it|they|this|that|only|code)\b", prose_joined, re.I))
    semicolons = prose_joined.count(";")
    bold_lead_bullets = len(re.findall(r"(?:^|\n)[•\-\*]?\s*[A-Z][A-Za-z0-9 /_-]{2,35}\.\s+[A-Z]", body_text))
    first_person_plural = len(re.findall(r"\b(we|our|us)\b", prose_joined, re.I))

    # Strip reference entries before scanning buzzwords (paper titles may contain
    # words like "robust" that are legitimate in a citation but flagged otherwise).
    body_no_refs = re.sub(
        r"\([12][09]\d{2}[a-z]?\)\.\s+.*?(?=\n[A-Z]|\Z)", "", body_text, flags=re.S
    )
    buzz_hits = {}
    for w in AI_BUZZWORDS:
        c = len(re.findall(rf"\b{re.escape(w)}\b", body_no_refs, re.I))
        if c:
            buzz_hits[w] = c
    trans_hits = {}
    for t in AI_TRANSITIONS:
        c = len(re.findall(rf"\b{re.escape(t)}\b", body_text, re.I))
        if c:
            trans_hits[t] = c

    openers = Counter(normalise_words(s)[0] for s in sents if normalise_words(s))
    top_opener_share = (openers.most_common(1)[0][1] / len(sents)) if openers and sents else 0.0

    # Similarity checks against existing workspace reports/docs
    refs = load_reference_corpus(pdf_path)
    ref_word_lists = [normalise_words(v) for v in refs.values()]
    body_5 = shingles(body_words, 5)
    body_8 = shingles(body_words, 8)
    ref_5: set[tuple[str, ...]] = set()
    ref_8: set[tuple[str, ...]] = set()
    for rw in ref_word_lists:
        ref_5 |= shingles(rw, 5)
        ref_8 |= shingles(rw, 8)

    overlap_5 = len(body_5 & ref_5) / max(1, len(body_5))
    overlap_8 = len(body_8 & ref_8) / max(1, len(body_8))
    longest_k, longest_sample = longest_common_ngram_len(body_words, ref_word_lists)

    # Sentence-level similarity against reference docs
    ref_sent_sets: list[tuple[str, set[str]]] = []
    for rname, rtxt in refs.items():
        for rs in extract_sentences(extract_prose_paragraphs(rtxt)):
            rw = set(normalise_words(rs))
            if len(rw) >= 8:
                ref_sent_sets.append((rname, rw))
    high_sim_sents = []
    for s in sents:
        sw = set(normalise_words(s))
        if len(sw) < 8:
            continue
        best_j = 0.0
        best_src = ""
        for rname, rw in ref_sent_sets:
            j = len(sw & rw) / len(sw | rw)
            if j > best_j:
                best_j = j
                best_src = rname
        if best_j >= 0.45:
            high_sim_sents.append({"jaccard": round(best_j, 3), "source": best_src, "sentence": s[:140]})

    # Factual alignment against eval/results/*.json
    latest = json.loads((ROOT / "eval/results/latest.json").read_text())
    live = json.loads((ROOT / "eval/results/live.json").read_text())
    facts = {
        "has_argon2": bool(re.search(r"\bargon2\b", body_text, re.I)),
        "no_false_bcrypt": not bool(re.search(r"\bbcrypt\b", body_text, re.I)),
        "mentions_scripted_pass": f"{latest['summary']['scenarios']['passed']}/{latest['summary']['scenarios']['total']}" in body_text or f"{latest['summary']['scenarios']['passed']} of {latest['summary']['scenarios']['total']}" in body_text,
        "mentions_live_pass": f"{live['summary']['scenarios']['passed']}/{live['summary']['scenarios']['total']}" in body_text or f"{live['summary']['scenarios']['passed']} of {live['summary']['scenarios']['total']}" in body_text,
        "mentions_entity_f1": "0.785" in body_text,
        "mentions_rerank_hit1": "0.857" in body_text,
        "mentions_verify_7_7": ("7/7" in body_text or "7 of 7" in body_text),
    }

    report = {
        "file": str(pdf_path),
        "structure": {
            "total_pages": len(pages),
            "blank_pages": blank_pages,
            "unresolved_toc_entries": unresolved_toc,
            "prose_words": len(body_words),
            "prose_paragraphs": len(prose_paras),
            "prose_sentences": len(sents),
        },
        "similarity_turnitin_proxy": {
            "reference_docs_checked": list(refs.keys()),
            "5gram_overlap_pct": round(100 * overlap_5, 3),
            "8gram_overlap_pct": round(100 * overlap_8, 3),
            "longest_common_ngram_words": longest_k,
            "longest_common_sample": longest_sample,
            "sentences_jaccard_ge_0_45": len(high_sim_sents),
            "flagged_sentences_sample": high_sim_sents[:10],
        },
        "ai_detection_stylometry": {
            "sentence_len_mean": round(mean_sl, 2),
            "sentence_len_stdev": round(sd_sl, 2),
            "sentence_burstiness_cv": round(cv_sl, 3),
            "short_sentences_le_10w_pct": round(100 * short_ratio, 1),
            "long_sentences_ge_26w_pct": round(100 * long_ratio, 1),
            "max_uniform_midlength_run": max_uniform_run,
            "paragraph_sent_count_stdev": round(para_sd, 2),
            "mattr_100w": round(mattr(body_words, 100), 3),
            "top_sentence_opener_pct": round(100 * top_opener_share, 1),
            "top_openers": openers.most_common(5),
            "em_dashes": em_dashes,
            "en_dashes_body": en_dashes_body,
            "rather_than_count": rather_than,
            "not_only_count": not_only,
            "antithesis_semicolon_count": antithesis_semicolon,
            "semicolon_count": semicolons,
            "first_person_plural_count": first_person_plural,
            "bold_lead_bullet_pattern_hits": bold_lead_bullets,
            "ai_buzzword_hits": buzz_hits,
            "ai_transition_hits": trans_hits,
        },
        "factual_consistency": facts,
    }

    # Gate checks
    gates = {
        "pages_ge_28": len(pages) >= 28,
        "no_blank_pages": len(blank_pages) == 0,
        "no_unresolved_toc": unresolved_toc == 0,
        "5gram_overlap_lt_2pct": report["similarity_turnitin_proxy"]["5gram_overlap_pct"] < 2.0,
        "8gram_overlap_lt_0_5pct": report["similarity_turnitin_proxy"]["8gram_overlap_pct"] < 0.5,
        "zero_high_sim_sentences": len(high_sim_sents) == 0,
        "burstiness_cv_ge_0_45": cv_sl >= 0.45,
        "short_sents_ge_14pct": short_ratio >= 0.14,
        "long_sents_ge_14pct": long_ratio >= 0.14,
        "zero_em_dashes": em_dashes == 0,
        "rather_than_le_3": rather_than <= 3,
        "semicolons_le_12": semicolons <= 12,
        "antithesis_semicolon_le_2": antithesis_semicolon <= 2,
        "first_person_voice_ge_20": first_person_plural >= 20,
        "zero_ai_buzzwords": sum(buzz_hits.values()) == 0,
        "zero_ai_transitions": sum(trans_hits.values()) == 0,
        "facts_all_true": all(facts.values()),
    }
    report["gates"] = gates
    report["all_passed"] = all(gates.values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit report PDF for similarity and AI patterns.")
    parser.add_argument("pdf", type=Path, help="Path to PDF report")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any gate fails")
    args = parser.parse_args()

    if not args.pdf.exists():
        print(f"File not found: {args.pdf}", file=sys.stderr)
        return 2

    result = run_audit(args.pdf)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.json_out:
        args.json_out.write_text(rendered + "\n")
    if args.strict and not result["all_passed"]:
        failed = [k for k, v in result["gates"].items() if not v]
        print(f"\nFAILED GATES: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
