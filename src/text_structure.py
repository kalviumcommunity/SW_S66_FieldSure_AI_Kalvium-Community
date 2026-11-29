"""Restore document structure lost during PDF text extraction.

``pypdf`` returns one line per visual line: paragraphs are hard-wrapped, headings
look like ordinary short lines, and bullet glyphs vary. The structural chunker
relies on Markdown headings and blank-line paragraph breaks, so this module
rebuilds that structure before chunking:

* wrapped lines are re-joined into paragraphs (including hyphenated breaks);
* short title-like lines that start a new block become ``## `` headings;
* bullet glyphs (•, ·, –, *, 1.) become ``- `` list items;
* page boundaries are kept as ``[[page:N]]`` marker lines so each chunk can be
  traced back to the page(s) it came from.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

PAGE_MARKER_RE = re.compile(r"\[\[page:(\d+)\]\]")
# Bullet glyphs seen in extracted PDFs: typographic bullets, dashes, the Symbol-font
# private-use bullet (U+F0B7) and DEL (U+007F), which some generators emit for "•".
_BULLET_GLYPHS = "-*•·▪◦‣●○■□–—\x7f"
_BULLET_RE = re.compile(rf"^(?:[{re.escape(_BULLET_GLYPHS)}]|\d{{1,2}}[.)])\s+(.*)$")
_MARKER_ONLY_RE = re.compile(rf"^(?:[{re.escape(_BULLET_GLYPHS)}]|\d{{1,2}}[.)])$")
_NUMBERED_HEADING_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z]")
_TERMINAL_PUNCTUATION = (".", "!", "?", ":", ";", ")", '"', "”", "’")
_TRAILING_CONNECTORS = {
    # Articles, prepositions and conjunctions only: headings such as "What dengue is" are valid.
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "with", "by", "from", "at", "than", "but",
}


_PAGE_NUMBER_LINE_RE = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.IGNORECASE)


def remove_page_furniture(pages: Sequence[str]) -> List[str]:
    """Drop page numbers and running headers/footers from per-page PDF text.

    A short line is treated as a running header/footer when it repeats on every
    page of a 2-page document, or on at least 60% of pages of a longer one.
    """
    page_lines = [[line.strip() for line in (page or "").splitlines()] for page in pages]
    total = len(page_lines)

    repeated: set[str] = set()
    if total >= 2:
        counts: dict[str, int] = {}
        for lines in page_lines:
            # Only lines with real words can be running headers; bare list markers repeat too.
            candidates = {line for line in lines if line and len(line) <= 100 and sum(ch.isalpha() for ch in line) >= 4}
            for line in candidates:
                counts[line] = counts.get(line, 0) + 1
        needed = total if total == 2 else max(2, int(total * 0.6 + 0.999))
        repeated = {line for line, count in counts.items() if count >= needed}

    cleaned_pages: List[str] = []
    for lines in page_lines:
        kept = [
            line for line in lines
            if not (line and (line in repeated or _PAGE_NUMBER_LINE_RE.fullmatch(line)))
        ]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def page_marker(page_number: int) -> str:
    """Return the marker line used to record a page boundary."""
    return f"[[page:{page_number}]]"


def join_pages(pages: Sequence[str]) -> str:
    """Join per-page text with page marker lines (pages are 1-indexed)."""
    parts: List[str] = []
    for number, page_text in enumerate(pages, start=1):
        parts.append(page_marker(number))
        parts.append(page_text or "")
    return "\n".join(parts)


def _is_page_marker(line: str) -> bool:
    return bool(PAGE_MARKER_RE.fullmatch(line.strip()))


def looks_like_heading(line: str, previous: Optional[str], following: Optional[str]) -> bool:
    """Heuristically decide whether a PDF text line is a section heading.

    A heading is a short line that starts a new block (document start or the
    previous line closed a sentence), is not a sentence itself, and is followed
    by body text rather than a lowercase continuation.
    """
    text = line.strip()
    if not text or len(text) > 80 or len(text.split()) > 9:
        return False
    if text.split()[-1].lower() in _TRAILING_CONNECTORS:
        return False  # "...the bites of" is a wrapped sentence, not a title
    if not (text[0].isupper() or text[0].isdigit()):
        return False
    if not any(ch.isalpha() for ch in text):
        return False
    if text.endswith((".", ",", ";", ":")):
        return False
    if _BULLET_RE.match(text) and not _NUMBERED_HEADING_RE.match(text):
        return False
    if following is None or not following.strip():
        return False
    next_text = following.strip()
    if next_text[0].islower():
        return False
    if previous is not None and previous.strip():
        prev = previous.strip()
        if not (prev.endswith(_TERMINAL_PUNCTUATION) or prev.startswith("## ")):
            return False
    return True


def restore_structure(text: str) -> str:
    """Rebuild headings, paragraphs and lists from hard-wrapped extracted text.

    Args:
        text: Raw text as returned by a PDF extractor (may contain page markers).

    Returns:
        Markdown-like text with ``## `` headings, blank-line separated
        paragraphs, ``- `` list items and preserved ``[[page:N]]`` markers.
    """
    if not text or not text.strip():
        return ""

    raw_lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    content_lines: List[str] = []
    pending_marker = False
    for line in raw_lines:
        if not line:
            continue
        if _MARKER_ONLY_RE.fullmatch(line):
            # A list marker extracted on its own line: attach it to the next line.
            pending_marker = True
            continue
        content_lines.append(f"- {line}" if pending_marker and not _is_page_marker(line) else line)
        pending_marker = False

    blocks: List[Tuple[str, str]] = []  # (kind, text) where kind in heading|para|bullet|marker
    current_kind: Optional[str] = None
    current_parts: List[str] = []

    def flush() -> None:
        nonlocal current_kind, current_parts
        if current_parts:
            joined = ""
            for part in current_parts:
                if joined.endswith("-") and len(joined) > 1 and joined[-2].isalpha() and part[:1].islower():
                    joined = joined[:-1] + part
                else:
                    joined = f"{joined} {part}" if joined else part
            blocks.append((current_kind or "para", joined.strip()))
        current_kind, current_parts = None, []

    previous_content: Optional[str] = None
    deferred_marker: Optional[str] = None
    for index, line in enumerate(content_lines):
        following = content_lines[index + 1] if index + 1 < len(content_lines) else None
        if following is not None and _is_page_marker(following):
            following = content_lines[index + 2] if index + 2 < len(content_lines) else None

        if _is_page_marker(line):
            if current_parts and following and following[:1].islower():
                # A sentence continues on the next page: keep the paragraph open and
                # record the page boundary right after it instead of splitting it.
                deferred_marker = line
                continue
            flush()
            blocks.append(("marker", line))
            continue

        if deferred_marker is not None and not line[:1].islower():
            flush()
            blocks.append(("marker", deferred_marker))
            deferred_marker = None

        if line.startswith("#"):
            flush()
            blocks.append(("heading", line.lstrip("#").strip()))
            previous_content = "## " + line
            continue

        if looks_like_heading(line, previous_content, following):
            flush()
            blocks.append(("heading", line))
            previous_content = "## " + line
            continue

        bullet = _BULLET_RE.match(line)
        if bullet:
            flush()
            current_kind, current_parts = "bullet", [bullet.group(1).strip()]
        elif current_kind == "bullet" and current_parts[-1].endswith((".", "!", "?")) and line[:1].isupper():
            # A finished list item followed by a capitalised line: a new paragraph starts.
            flush()
            current_kind, current_parts = "para", [line]
        else:
            if current_kind is None:
                current_kind = "para"
            current_parts.append(line)
        previous_content = line
    flush()
    if deferred_marker is not None:
        blocks.append(("marker", deferred_marker))

    output: List[str] = []
    for position, (kind, value) in enumerate(blocks):
        prev_kind = blocks[position - 1][0] if position else None
        if kind == "heading":
            output.extend(["", f"## {value}", ""])
        elif kind == "bullet":
            if prev_kind != "bullet":
                output.append("")
            output.append(f"- {value}")
        elif kind == "marker":
            output.extend(["", value, ""])
        else:
            output.extend(["", value, ""])

    rebuilt = "\n".join(output)
    rebuilt = re.sub(r"\n{3,}", "\n\n", rebuilt)
    return rebuilt.strip()


def strip_page_markers(text: str) -> str:
    """Remove page marker lines and tidy the blank lines they leave behind."""
    without = PAGE_MARKER_RE.sub("", text)
    without = re.sub(r"[ \t]+\n", "\n", without)
    return re.sub(r"\n{3,}", "\n\n", without).strip()


def assign_pages(chunk_texts: Sequence[str]) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Attach page ranges to ordered chunks and remove the page markers.

    Chunks are produced in document order, so the "current page" carries over
    from one chunk to the next. A chunk that contains no marker lies entirely
    on the current page.

    Args:
        chunk_texts: Chunk texts in document order (may contain page markers).

    Returns:
        List of ``(clean_text, page_start, page_end)``. Pages are ``None`` when
        the source text carried no page markers at all.
    """
    has_markers = any(PAGE_MARKER_RE.search(text) for text in chunk_texts)
    current: Optional[int] = None
    results: List[Tuple[str, Optional[int], Optional[int]]] = []

    for text in chunk_texts:
        markers = [int(value) for value in PAGE_MARKER_RE.findall(text)]
        body = re.sub(r"^\[Section:[^\]]*\]\s*", "", text.strip())
        starts_on_marker = bool(markers) and body.startswith("[[page:")

        if markers:
            first = markers[0] if (starts_on_marker or current is None) else current
            last = markers[-1]
        else:
            first = last = current
        current = last if markers else current

        if has_markers and first is None:
            first = last = 1
        if first is not None and last is not None and last < first:
            first, last = last, first
        results.append((strip_page_markers(text), first, last))

    return results
