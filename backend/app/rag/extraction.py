"""Text extraction with page numbers preserved.

Lifecycle role: the first step of ingestion. Page numbers are kept because a
citation that cannot be located in the source document is not a citation --
the user has to be able to open the file and find the sentence.

Three formats, each with a different notion of a page:

``.txt`` / ``.md``
    One page. There are no page breaks to preserve.
``.pdf``
    Real pages, from the file itself.
``.docx``
    No page concept at all -- pagination is a rendering decision Word makes at
    print time, and the file does not record it. Paragraphs are grouped into
    synthetic pages of a fixed size so a citation still points somewhere
    findable, and the document records that its pages are synthetic rather
    than pretending otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.rag.chunking import Page

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}

#: Paragraphs per synthetic DOCX page. Roughly a printed page at normal
#: spacing; the exact number matters less than it being stable.
DOCX_PARAGRAPHS_PER_PAGE = 18

#: A PDF page with less text than this is almost certainly a scan. Extracting
#: nothing from a scanned page silently produces a document with no content,
#: so it is counted and surfaced rather than skipped.
MIN_CHARS_FOR_REAL_TEXT = 20


class UnsupportedDocument(Exception):
    """The file type is not supported, or nothing could be extracted."""


@dataclass
class Extraction:
    pages: list[Page]
    #: True when page numbers were invented rather than read from the file.
    synthetic_pages: bool = False
    #: Pages that yielded no usable text -- scans, or images.
    empty_pages: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.empty_pages is None:
            self.empty_pages = []

    @property
    def total_characters(self) -> int:
        return sum(len(p.text) for p in self.pages)


def extract(path: Path, suffix: str) -> Extraction:
    lowered = suffix.lower()
    if lowered in TEXT_SUFFIXES:
        return _extract_text(path)
    if lowered in PDF_SUFFIXES:
        return _extract_pdf(path)
    if lowered in DOCX_SUFFIXES:
        return _extract_docx(path)
    raise UnsupportedDocument(f"unsupported file type {suffix!r}")


def _extract_text(path: Path) -> Extraction:
    return Extraction(
        pages=[Page(number=1, text=path.read_text(encoding="utf-8", errors="replace"))]
    )


def _extract_pdf(path: Path) -> Extraction:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
    except (PdfReadError, OSError, ValueError) as exc:
        raise UnsupportedDocument(f"could not read the PDF: {exc}") from exc

    if reader.is_encrypted:
        # An empty-password decrypt covers the common "protected but not
        # password-protected" case; anything else is reported, not guessed at.
        try:
            if reader.decrypt("") == 0:
                raise UnsupportedDocument("the PDF is password-protected")
        except Exception as exc:
            raise UnsupportedDocument("the PDF is password-protected") from exc

    pages: list[Page] = []
    empty: list[int] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = _tidy_pdf_text(text)
        if len(text.strip()) < MIN_CHARS_FOR_REAL_TEXT:
            empty.append(index)
        pages.append(Page(number=index, text=text))

    if not pages:
        raise UnsupportedDocument("the PDF has no pages")
    if len(empty) == len(pages):
        raise UnsupportedDocument(
            f"no text could be extracted from any of the {len(pages)} page(s). "
            "This is usually a scanned document, which needs OCR."
        )
    return Extraction(pages=pages, empty_pages=empty)


#: A line that is short, numbered, or shouting is a heading, not prose that
#: wrapped. Joining it to the next line destroys the section structure the
#: chunker and the citation metadata both depend on.
_HEADING_LINE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+\S.*|[A-Z][A-Z \t&/'\-,()]{3,60}|#{1,6}\s+.+)\s*$"
)
_ENDS_SENTENCE = re.compile(r"[.!?:;]['\")\]]?\s*$")


def _tidy_pdf_text(text: str) -> str:
    """Reflow PDF text into paragraphs.

    PDF extraction returns one line per rendered line, hyphenated across the
    layout's wrap points. Two failure modes to avoid: leaving it alone makes
    every line its own paragraph and the chunker emits one-line chunks;
    joining everything makes the whole page one paragraph and section headings
    disappear into the prose.

    A line is joined to the previous one only when the previous line was
    clearly cut mid-sentence. Headings, numbered clauses and sentence ends
    start a new block.
    """
    # De-hyphenate across a wrap before anything else, or "de-\nfect" survives
    # as two tokens.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append(" ".join(current).strip())
            current.clear()

    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", raw_line).strip()
        if not line:
            flush()
            continue
        if _HEADING_LINE.match(line):
            flush()
            blocks.append(line)
            continue
        if current and not _ENDS_SENTENCE.search(current[-1]):
            current.append(line)
        else:
            flush()
            current.append(line)
    flush()

    return "\n\n".join(b for b in blocks if b).strip()


def _extract_docx(path: Path) -> Extraction:
    from docx import Document as DocxDocument
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = DocxDocument(str(path))
    except (PackageNotFoundError, OSError, ValueError) as exc:
        raise UnsupportedDocument(f"could not read the DOCX: {exc}") from exc

    blocks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        # Word headings carry their level in the style name. Re-emitting them
        # as Markdown lets the chunker's heading detection work on DOCX too,
        # so section metadata survives the format.
        style = (paragraph.style.name or "") if paragraph.style else ""
        if style.startswith("Heading"):
            level = "".join(c for c in style if c.isdigit()) or "1"
            blocks.append(f"{'#' * min(int(level), 6)} {text}")
        else:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    if not blocks:
        raise UnsupportedDocument("the DOCX contains no text")

    pages: list[Page] = []
    for index in range(0, len(blocks), DOCX_PARAGRAPHS_PER_PAGE):
        chunk = blocks[index : index + DOCX_PARAGRAPHS_PER_PAGE]
        pages.append(Page(number=index // DOCX_PARAGRAPHS_PER_PAGE + 1, text="\n\n".join(chunk)))
    return Extraction(pages=pages, synthetic_pages=True)


def supported_suffixes() -> set[str]:
    return TEXT_SUFFIXES | PDF_SUFFIXES | DOCX_SUFFIXES


def extract_text(path: Path, suffix: str) -> list[Page]:
    """Backwards-compatible shim used by the ingestion service."""
    return extract(path, suffix).pages
