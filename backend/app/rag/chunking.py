"""Chunking.

Lifecycle role: turns an extracted document into retrievable passages.

Design notes that matter for the retrieval eval:

* Chunks are built from **paragraphs**, never mid-sentence, so a citation
  shown to the user is a readable unit.
* ``page_number`` and ``section_heading`` ride along in metadata because a
  citation without them is not checkable by a human.
* Size and overlap are configuration, not constants, because Phase 4 tunes
  them against Precision@K / Recall@K.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Deliberately crude: ~4 characters per token is close enough for chunk
# sizing, and avoids making the chunker depend on a tokenizer (and therefore
# on which model is configured).
CHARS_PER_TOKEN = 4

HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s+(?P<md>.+?)\s*$"  # markdown heading
    r"|(?P<numbered>\d+(?:\.\d+)*\.?\s+[A-Z][^.!?]{2,80})\s*$"  # "3.1 Termination"
    r"|(?P<upper>[A-Z][A-Z \t&/'-]{3,60})\s*$)",  # ALL CAPS heading
)


@dataclass
class Page:
    number: int
    text: str


@dataclass
class TextChunk:
    text: str
    ordinal: int
    page_number: int | None = None
    section_heading: str | None = None
    token_count: int = 0
    char_span: tuple[int, int] = field(default=(0, 0))


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def detect_heading(block: str) -> str | None:
    if "\n" in block.strip():
        return None
    match = HEADING_RE.match(block.strip())
    if not match:
        return None
    return (match.group("md") or match.group("numbered") or match.group("upper") or "").strip()


def split_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


def chunk_pages(
    pages: list[Page],
    *,
    chunk_tokens: int = 320,
    overlap_tokens: int = 64,
) -> list[TextChunk]:
    """Pack paragraphs into chunks of roughly ``chunk_tokens``.

    Overlap is applied by carrying whole trailing paragraphs into the next
    chunk rather than slicing text, so no chunk ever starts mid-sentence.
    """
    chunks: list[TextChunk] = []
    buffer: list[str] = []
    buffer_tokens = 0
    current_heading: str | None = None
    buffer_page: int | None = None
    ordinal = 0

    def flush() -> None:
        nonlocal buffer, buffer_tokens, ordinal, buffer_page
        if not buffer:
            return
        body = "\n\n".join(buffer)
        chunks.append(
            TextChunk(
                text=body,
                ordinal=ordinal,
                page_number=buffer_page,
                section_heading=current_heading,
                token_count=estimate_tokens(body),
            )
        )
        ordinal += 1
        # Carry trailing paragraphs back as overlap.
        carried: list[str] = []
        carried_tokens = 0
        for paragraph in reversed(buffer):
            tokens = estimate_tokens(paragraph)
            if carried_tokens + tokens > overlap_tokens:
                break
            carried.insert(0, paragraph)
            carried_tokens += tokens
        buffer = carried
        buffer_tokens = carried_tokens

    for page in pages:
        for block in split_paragraphs(page.text):
            heading = detect_heading(block)
            if heading:
                # A heading starts a new section: flush so chunks do not
                # straddle two sections, then attach it to what follows.
                flush()
                buffer = []
                buffer_tokens = 0
                current_heading = heading
                continue
            tokens = estimate_tokens(block)
            if buffer and buffer_tokens + tokens > chunk_tokens:
                flush()
            if not buffer:
                buffer_page = page.number
            buffer.append(block)
            buffer_tokens += tokens

    # Final flush must not re-carry overlap.
    if buffer:
        body = "\n\n".join(buffer)
        chunks.append(
            TextChunk(
                text=body,
                ordinal=ordinal,
                page_number=buffer_page,
                section_heading=current_heading,
                token_count=estimate_tokens(body),
            )
        )
    return chunks
