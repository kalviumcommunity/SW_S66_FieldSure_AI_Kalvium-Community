"""Lightweight lexical helpers shared by retrieval and answer synthesis.

Provides query/content term extraction with a small suffix-stripping stemmer so
that keyword matching tolerates simple word-form changes ("mosquitoes" vs
"mosquito", "vaccination" vs "vaccine", "washing" vs "wash"). Standard library
only; this is intentionally simpler than a full Porter stemmer.
"""

from __future__ import annotations

import re
from typing import Iterable, Set

from src.rag_pipeline import STOP_WORDS

# Words that carry no topical meaning in a question ("please explain what the
# document says about ...") and would otherwise dilute keyword coverage.
QUERY_FILLER_WORDS: Set[str] = {
    "according", "also", "anything", "ask", "describe", "detail", "details",
    "document", "documents", "explain", "give", "guidance", "guide", "guideline",
    "guidelines", "help", "information", "know", "list", "mention", "mentioned",
    "please", "say", "says", "show", "tell", "thing", "things", "uploaded",
    "way", "ways", "would", "yes", "must", "need", "needs", "can", "may",
    "might", "like", "get", "one", "use", "used", "using", "around", "actually",
    "really", "basically", "exactly", "kind", "sort",
}

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9']*|[0-9]+(?:\.[0-9]+)?")
_DOUBLE_CONSONANT_RE = re.compile(r"([b-df-hj-np-tv-z])\1$")


def stem(word: str) -> str:
    """Reduce an English word to a crude stem for keyword matching.

    Examples:
        >>> stem("mosquitoes"), stem("vaccination"), stem("washing")
        ('mosquito', 'vaccin', 'wash')
    """
    w = word.lower().strip("'")
    if len(w) <= 3 or w.isdigit():
        return w

    if w.endswith("'s"):
        w = w[:-2]
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("oes") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("es") and len(w) > 4 and (w[-3] in "sxz" or w[-4:-2] in ("ch", "sh")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]

    for suffix in ("ations", "ation", "ingly", "ing", "edly", "ed", "ly", "ment", "ness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            w = w[: -len(suffix)]
            if suffix in ("ing", "ed") and _DOUBLE_CONSONANT_RE.search(w) and not w.endswith(("ll", "ss", "zz")):
                w = w[:-1]
            break

    for suffix in ("ate", "ive", "ize", "ise"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            w = w[: -len(suffix)]
            break

    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens (letters/digits, apostrophes kept)."""
    return [token.lower() for token in _WORD_RE.findall(text or "")]


def content_terms(text: str, drop_query_filler: bool = False) -> Set[str]:
    """Return the set of stemmed content terms in ``text``.

    Args:
        text: Input text (question or passage).
        drop_query_filler: Also drop conversational question words such as
            "explain" or "according" (use this for user questions).

    Returns:
        Set of stemmed terms with stop words and very short tokens removed.
    """
    terms: Set[str] = set()
    for token in tokenize(text):
        if token in STOP_WORDS or len(token) < 3 and not token.isdigit():
            continue
        if drop_query_filler and token in QUERY_FILLER_WORDS:
            continue
        terms.add(stem(token))
    return terms


def coverage(query_terms: Iterable[str], passage_terms: Set[str]) -> float:
    """Fraction of query terms present in a passage (0.0 when no query terms)."""
    query = set(query_terms)
    if not query:
        return 0.0
    return len(query & passage_terms) / len(query)
