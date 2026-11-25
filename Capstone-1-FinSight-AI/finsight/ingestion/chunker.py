"""Structure-aware chunking.

1. Split each page on markdown headings so a chunk never mixes two sections.
2. Keep tables whole (splitting a table destroys its meaning) and tag them type=table.
3. Recursively split long sections on paragraph -> line -> sentence boundaries
   with overlap, so no fact is cut in half.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from finsight.ingestion.loaders import LoadedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
TABLE_BLOCK_RE = re.compile(r"(?:^\|.*\|[ \t]*\n?){2,}", re.MULTILINE)
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _split_recursive(text: str, size: int, overlap: int, seps: list[str] = SEPARATORS) -> list[str]:
    """[W1] TODO - Recursive character splitting (Module 6, Session 4: chunking strategies).

    Requirements (see tests/test_chunker.py):
      - If `text` fits in `size`, return [text] (or [] if empty).
      - Otherwise split on the FIRST separator in `seps` that occurs in the text
        (paragraph -> line -> sentence -> word) and greedily pack parts into pieces <= size.
      - A part that is itself longer than `size` must be split recursively with the remaining separators.
      - Consecutive pieces should share ~`overlap` characters so facts are not cut in half.
      - If no separator exists, fall back to a fixed-size sliding window.
      - Every returned piece must be <= size characters and stripped.
    """
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    sep = next((s for s in seps if s in text), "")
    # TODO 1: if sep == "" (no separator left): sliding window - pieces of `size` characters,
    #         each one starting (size - overlap) characters after the previous one.
    # TODO 2: split the text on `sep` and greedily add parts to the current piece while it stays <= size.
    # TODO 3: a part that is longer than `size` on its own -> split it recursively with the separators
    #         that come AFTER `sep` in `seps`.
    # TODO 4: when you start a new piece, begin it with the last `overlap` characters of the previous piece.
    # TODO 5: return the stripped, non-empty pieces.
    raise NotImplementedError("W1: implement _split_recursive")


def _sections(text: str) -> list[tuple[str, str]]:
    """[W1] TODO - Split a page into (heading_path, body) pairs using markdown headings.

    Example: '## Financial Highlights' followed by '### Asset Quality' gives the heading path
    'Report > Financial Highlights > Asset Quality' for the text under it.
      - Use HEADING_RE. Keep a stack of (level, title); pop deeper-or-equal levels on a new heading.
      - Text before the first heading gets the heading path "".
      - Skip sections whose body is empty/whitespace.
      - If there are no headings at all, return [("", text)].
    """
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    # TODO 1: text before the first heading (if not blank) -> out.append(("", that text)).
    # TODO 2: for each heading match m: level = len(m.group(1)), title = m.group(2).strip();
    #         remove stack entries with level >= this level, then push (level, title).
    # TODO 3: body = the text between the end of this heading and the start of the next one (or the end of the page);
    #         skip blank bodies; append (" > ".join(titles in the stack), body).
    # TODO 4: return out.
    raise NotImplementedError("W1: implement _sections")


def chunk_document(doc: LoadedDocument, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """[W1] TODO - Turn a loaded document into chunks ready for indexing.

    For every page in doc.pages:
      - Split page.text into (section, body) pairs with _sections.
      - Every markdown table in a body (find them with TABLE_BLOCK_RE) becomes ONE chunk of type "table".
        Never split a table.
      - Remove the tables from the body, split the remaining prose with _split_recursive(prose, size, overlap)
        and keep pieces of at least 40 characters (drops stray fragments such as lone page numbers) as type "text".
      - Tables the PDF loader extracted separately (page.tables) also become "table" chunks, with section "".
    Every chunk's metadata: {"doc_id", "title", "source", "page", "section", "type"} - citations are built from these.
    """
    chunks: list[Chunk] = []

    def add(text: str, page: int, section: str, kind: str) -> None:
        # The section path prefix helps the embedding "know" where the text came from.
        content = f"[{section}]\n{text}" if section else text
        cid = hashlib.sha1(f"{doc.doc_id}:{page}:{len(chunks)}:{text[:50]}".encode()).hexdigest()[:16]
        # TODO 1: append Chunk(chunk_id=cid, doc_id=doc.doc_id, text=content, metadata={...}) to `chunks`
        #         with metadata keys doc_id, title, source, page, section and type (= kind).
        raise NotImplementedError("W1: finish add() in chunk_document")

    # TODO 2: for each page, for each (section, body) in _sections(page.text):
    #           - add(table.strip(), page.page, section, "table") for every table in TABLE_BLOCK_RE.findall(body)
    #           - prose = TABLE_BLOCK_RE.sub("\n", body); add every _split_recursive(prose, size, overlap) piece of
    #             40+ characters as "text".
    # TODO 3: add every table in page.tables with section "" and type "table"; then return chunks.
    raise NotImplementedError("W1: implement chunk_document")
