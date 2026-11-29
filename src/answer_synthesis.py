"""Grounded answer synthesis for the runtime knowledge base.

Pipeline for one question::

    hybrid search -> evidence guardrail -> answer synthesis -> cited sources

* **Evidence guardrail** (``select_evidence``): refuses when the best retrieved
  chunk scores below ``MIN_EVIDENCE_SCORE`` and keeps only chunks close to the
  best one, so weak matches are never cited.
* **Extractive mode** (default, ``ANSWER_MODE=extractive``): selects the
  sentences / list items from the evidence that best answer the question and
  returns them verbatim with ``[n]`` citations. Nothing is paraphrased, so every
  statement is traceable to a highlighted span in a source passage. Works
  offline with no API key.
* **LLM mode** (``ANSWER_MODE=llm``): sends the numbered evidence to the
  configured OpenAI-compatible chat model with strict grounding instructions.
  Any LLM failure (bad key, retired model, timeout) falls back to extractive
  mode and the response says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.lexical import content_terms, coverage, stem
from src.rag_pipeline import STOP_WORDS

logger = logging.getLogger("fieldsure.answer_synthesis")

REPO_ROOT = Path(__file__).resolve().parent.parent
LLM_PROMPT_FILE = REPO_ROOT / "prompts" / "system_prompt_grounded_rag.txt"

STATUS_ANSWERED = "answered"
STATUS_REFUSED = "refused_weak_context"

# Guardrail thresholds (calibrated on the demo corpus with MiniLM embeddings;
# see DEMO_GUIDE.md). Scores are hybrid scores in [0, 1].
MIN_EVIDENCE_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.42"))
RELATIVE_EVIDENCE_CUTOFF = 0.8
CONFIDENT_MATCH_SCORE = 0.7  # above this, an unknown name in the question does not block answering
MAX_EVIDENCE_CHUNKS = 4
MIN_UNIT_SCORE = 0.25
RELATIVE_UNIT_CUTOFF = 0.7
MAX_ANSWER_POINTS = 4

SAFETY_NOTICE = (
    "FieldSure AI is an informational assistant, not a diagnostic tool. "
    "Refer anyone with severe or worsening symptoms to the nearest health facility."
)
REFUSAL_NOT_FOUND = (
    "I couldn't find this in the indexed documents, so I won't guess. "
    "Try rephrasing the question, or upload a document that covers this topic."
)
REFUSAL_EMPTY_KB = (
    "No documents have been indexed yet. Upload a PDF, Markdown or text document, "
    "then ask your question again."
)
LLM_NOT_FOUND_SENTINEL = "NOT_IN_SOURCES"

DEFAULT_LLM_SYSTEM_PROMPT = (
    "You are FieldSure AI, an assistant for public health field workers. "
    "Answer ONLY from the numbered sources provided. Every sentence or bullet must end with the "
    "citation number(s) of the source(s) that support it, for example [1] or [1][3]. "
    "Do not use outside knowledge, do not diagnose, and do not give medicine doses unless a source states them. "
    f"If the sources do not contain the answer, reply with exactly: {LLM_NOT_FOUND_SENTINEL}"
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•·]|\d{1,2}[.)])\s+(.*)$")
_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


# ---------------------------------------------------------------------------
# Evidence guardrail
# ---------------------------------------------------------------------------

@dataclass
class EvidenceDecision:
    """Whether retrieval supports answering, and which chunks may be cited."""

    answerable: bool
    evidence: List[Dict[str, Any]]
    top_score: float
    reason: str


def select_evidence(
    results: Sequence[Dict[str, Any]],
    min_score: float = MIN_EVIDENCE_SCORE,
    relative_cutoff: float = RELATIVE_EVIDENCE_CUTOFF,
    max_chunks: int = MAX_EVIDENCE_CHUNKS,
) -> EvidenceDecision:
    """Apply the retrieval guardrail to ranked search results.

    Args:
        results: Hybrid search results, best first, each with a ``score``.
        min_score: Minimum score the best chunk must reach to answer at all.
        relative_cutoff: Supporting chunks must score at least this fraction of the best.
        max_chunks: Maximum number of chunks passed to synthesis.
    """
    if not results:
        return EvidenceDecision(False, [], 0.0, "no_results")
    top = float(results[0].get("score", 0.0))
    if top < min_score:
        return EvidenceDecision(False, [], top, "below_threshold")
    floor = max(min_score, top * relative_cutoff)
    evidence = [chunk for chunk in results if float(chunk.get("score", 0.0)) >= floor][:max_chunks]
    return EvidenceDecision(True, evidence, top, "strong_context")


# ---------------------------------------------------------------------------
# Extractive synthesis
# ---------------------------------------------------------------------------

@dataclass
class AnswerUnit:
    """A sentence or list block that can be quoted as part of an answer."""

    source_index: int
    position: int
    text: str
    highlights: List[str]
    is_list_item: bool = False
    score: float = 0.0
    context: str = ""  # section heading, used to contextualise the unit for embedding


@dataclass
class SynthesizedAnswer:
    """Answer text plus provenance for each cited source."""

    text: str
    generator: str
    refused: bool = False
    highlights: Dict[int, List[str]] = field(default_factory=dict)
    note: Optional[str] = None


def _strip_section_tag(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith("[Section:"):
        end = stripped.find("]")
        if end != -1:
            return stripped[end + 1:].lstrip()
    return stripped


def split_into_units(passage: str, source_index: int, context: str = "") -> List[AnswerUnit]:
    """Split a passage into quotable sentences and list blocks.

    A sentence ending in ``:`` followed by bullet items becomes one merged unit
    (so "Warning signs include:" keeps its list), and each item is also offered
    as its own unit so a specific question can quote just the relevant step.
    """
    units: List[AnswerUnit] = []
    paragraph: List[str] = []
    lines = _strip_section_tag(passage).splitlines()

    def add(text: str, highlights: List[str], is_list_item: bool = False) -> None:
        units.append(AnswerUnit(source_index, len(units), text, highlights, is_list_item, context=context))

    def flush_paragraph() -> None:
        if not paragraph:
            return
        text = " ".join(part.strip() for part in paragraph)
        paragraph.clear()
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            # Keep real sentences, plus short list lead-ins such as "Signs include:".
            if len(sentence) >= 20 or (sentence.endswith(":") and len(sentence) >= 6):
                add(sentence, [sentence])

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("#") or line.startswith("[[page:"):
            flush_paragraph()
            index += 1
            continue
        bullet = _BULLET_LINE_RE.match(line)
        if not bullet:
            paragraph.append(line)
            index += 1
            continue

        flush_paragraph()
        items: List[str] = []
        while index < len(lines):
            current = lines[index].strip()
            match = _BULLET_LINE_RE.match(current)
            if match:
                items.append(match.group(1).strip())
            elif current and items and not current.startswith("#"):
                items[-1] = f"{items[-1]} {current}"
            else:
                break
            index += 1

        lead = units[-1] if units and units[-1].text.endswith(":") else None
        if lead is not None:
            units.pop()
            joined = "; ".join(item.rstrip(".;,") for item in items)
            add(f"{lead.text} {joined}.", [lead.text, *items])
        for item in items:
            if len(item) >= 25:
                add(item, [item], is_list_item=True)
    flush_paragraph()
    return units


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(first, second))
    norm = math.sqrt(sum(a * a for a in first)) * math.sqrt(sum(b * b for b in second))
    return dot / norm if norm else 0.0


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _is_near_duplicate(candidate: AnswerUnit, chosen: Sequence[AnswerUnit]) -> bool:
    cand_norm = _normalise(candidate.text)
    cand_terms = content_terms(candidate.text)
    for other in chosen:
        other_norm = _normalise(other.text)
        if cand_norm in other_norm or other_norm in cand_norm:
            return True
        other_terms = content_terms(other.text)
        union = cand_terms | other_terms
        if union and len(cand_terms & other_terms) / len(union) > 0.75:
            return True
    return False


def focus_question(question: str, shared_terms: set) -> Optional[str]:
    """Drop question words that every candidate sentence shares (document/section topic).

    "Which painkillers should be avoided in dengue?" inside the dengue guide becomes
    "Which painkillers should be avoided in": what distinguishes the right sentence is
    "painkillers ... avoided", not "dengue". Returns None when nothing distinctive is left.
    """
    words = [word for word in question.split() if stem(re.sub(r"[^\w']", "", word.lower())) not in shared_terms]
    focused = " ".join(words)
    if focused == question or not content_terms(focused, drop_query_filler=True):
        return None
    return focused


def score_units(
    question: str,
    units: Sequence[AnswerUnit],
    embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    context_terms: Optional[Dict[int, set]] = None,
    chunk_weights: Optional[Dict[int, float]] = None,
) -> None:
    """Score units in place.

    base  = 0.65 x semantic similarity + 0.35 x discriminative keyword coverage
    score = base x (0.6 + 0.4 x chunk_weight), chunk_weight = (chunk score / best)^3

    * Each unit is embedded together with its section heading, so a sentence such
      as "empty containers weekly" still matches a question about mosquitoes.
    * Semantic similarity averages the full question and the *focus* question (topic
      words shared by the evidence removed), so topical-but-unhelpful sentences such
      as "There is no specific treatment for dengue" do not outrank the answer.
    * Keyword coverage likewise ignores query terms found in the unit's document title
      or section heading.
    * The chunk weight prefers sentences from the best-matching chunk without
      changing the order of sentences within one chunk.
    """
    if not units:
        return
    shared_all: set = set().union(*(context_terms or {}).values()) if context_terms else set()
    query_terms = content_terms(question, drop_query_filler=True)
    semantic: List[float] = [0.0] * len(units)
    if embed_fn is not None:
        focused = focus_question(question, shared_all)
        texts = [f"{unit.context}: {unit.text}" if unit.context else unit.text for unit in units]
        queries = [question] + ([focused] if focused else [])
        vectors = embed_fn([*queries, *texts])
        query_vectors, unit_vectors = vectors[: len(queries)], vectors[len(queries):]
        semantic = [
            sum(max(0.0, _cosine(query_vector, vector)) for query_vector in query_vectors) / len(query_vectors)
            for vector in unit_vectors
        ]

    for unit, sem in zip(units, semantic):
        shared = (context_terms or {}).get(unit.source_index, set())
        focus_terms = (query_terms - shared) or query_terms
        if len(unit.highlights) > 1:
            # Merged "lead-in: item; item; ..." blocks: score keywords on the lead-in plus
            # the single best item, so long lists don't win just by containing more words.
            lead, items = unit.highlights[0], unit.highlights[1:]
            kw = max(coverage(focus_terms, content_terms(f"{lead} {item}")) for item in items)
        else:
            kw = coverage(focus_terms, content_terms(unit.text))
        base = 0.65 * sem + 0.35 * kw if embed_fn is not None else kw
        weight = (chunk_weights or {}).get(unit.source_index, 1.0) ** 3
        # On a near-tie, quote the specific list item rather than the whole merged list.
        length_factor = 0.95 if len(unit.highlights) > 1 else 1.0
        unit.score = round(base * (0.6 + 0.4 * weight) * length_factor, 4)


def _with_citation(text: str, marker: str) -> str:
    stripped = text.rstrip()
    if stripped and stripped[-1] in ".!?":
        return f"{stripped[:-1]} {marker}{stripped[-1]}"
    return f"{stripped} {marker}"


def extractive_answer(
    question: str,
    evidence: Sequence[Dict[str, Any]],
    embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    max_points: int = MAX_ANSWER_POINTS,
) -> SynthesizedAnswer:
    """Build a cited answer by quoting the best-matching sentences from the evidence."""
    units: List[AnswerUnit] = []
    context_terms: Dict[int, set] = {}
    chunk_weights: Dict[int, float] = {}
    top_score = max((float(chunk.get("score") or 0.0) for chunk in evidence), default=0.0)
    for source_index, chunk in enumerate(evidence, start=1):
        meta = chunk.get("metadata", {})
        section = str(meta.get("section") or "")
        units.extend(split_into_units(str(chunk.get("text", "")), source_index, context=section))
        # Document-title words are shared by every sentence of that document, so they
        # cannot distinguish sentences. Section words still can (they differ per chunk).
        context_terms[source_index] = content_terms(str(meta.get("document_title") or ""))
        chunk_score = float(chunk.get("score") or 0.0)
        chunk_weights[source_index] = chunk_score / top_score if top_score > 0 else 1.0
    # Never quote fragments: sentences cut by chunk overlap start in lowercase, and
    # sentences cut by a page or chunk boundary lack closing punctuation.
    units = [
        unit for unit in units
        if unit.is_list_item or (not unit.text[:1].islower() and unit.text.rstrip()[-1:] in ".!?:)\"”")
    ]
    if not units:
        return SynthesizedAnswer(REFUSAL_NOT_FOUND, "extractive", refused=True)

    score_units(question, units, embed_fn, context_terms, chunk_weights)
    ranked = sorted(units, key=lambda unit: unit.score, reverse=True)
    best = ranked[0].score
    if best < MIN_UNIT_SCORE:
        return SynthesizedAnswer(REFUSAL_NOT_FOUND, "extractive", refused=True)

    floor = max(MIN_UNIT_SCORE, best * RELATIVE_UNIT_CUTOFF)
    chosen: List[AnswerUnit] = []
    for unit in ranked:
        if unit.score < floor or len(chosen) >= max_points:
            break
        if not _is_near_duplicate(unit, chosen):
            chosen.append(unit)
    chosen.sort(key=lambda unit: (unit.source_index, unit.position))

    highlights: Dict[int, List[str]] = {}
    for unit in chosen:
        highlights.setdefault(unit.source_index, []).extend(unit.highlights)

    lines = [_with_citation(unit.text, f"[{unit.source_index}]") for unit in chosen]
    text = lines[0] if len(lines) == 1 else "\n".join(f"- {line}" for line in lines)
    return SynthesizedAnswer(text=text, generator="extractive", highlights=highlights)


# ---------------------------------------------------------------------------
# LLM synthesis (optional)
# ---------------------------------------------------------------------------

def _load_llm_system_prompt() -> str:
    try:
        text = LLM_PROMPT_FILE.read_text(encoding="utf-8").strip()
        return text.replace("{NOT_FOUND}", LLM_NOT_FOUND_SENTINEL) if text else DEFAULT_LLM_SYSTEM_PROMPT
    except OSError:
        return DEFAULT_LLM_SYSTEM_PROMPT


def _source_heading(index: int, chunk: Dict[str, Any]) -> str:
    meta = chunk.get("metadata", {})
    parts = [f"[{index}] {meta.get('document_title') or meta.get('source') or 'Document'}"]
    if meta.get("section"):
        parts.append(f"section: {meta['section']}")
    if meta.get("page_start"):
        parts.append(f"page {meta['page_start']}")
    return " — ".join(parts)


def build_llm_messages(question: str, evidence: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build system + user messages with numbered evidence blocks."""
    blocks = [
        f"{_source_heading(index, chunk)}\n{_strip_section_tag(str(chunk.get('text', '')))}"
        for index, chunk in enumerate(evidence, start=1)
    ]
    user = (
        "Sources:\n\n" + "\n\n".join(blocks)
        + f"\n\nQuestion: {question.strip()}\n\n"
        "Answer in at most 6 short bullet points or 120 words, citing sources like [1]."
    )
    return [
        {"role": "system", "content": _load_llm_system_prompt()},
        {"role": "user", "content": user},
    ]


def llm_answer(question: str, evidence: Sequence[Dict[str, Any]], client: Any) -> SynthesizedAnswer:
    """Generate a grounded answer with an OpenAI-compatible chat client.

    Raises:
        Exception: Any client error is propagated so the caller can fall back.
    """
    result = client.create_chat_completion(
        messages=build_llm_messages(question, evidence),
        temperature=0.1,
        max_tokens=500,
    )
    text = (result.content or "").strip()
    model = getattr(getattr(client, "config", None), "chat_model", "llm")
    if not text or LLM_NOT_FOUND_SENTINEL in text:
        return SynthesizedAnswer(REFUSAL_NOT_FOUND, f"llm:{model}", refused=True)
    # Drop citation markers that point at sources that were not provided.
    text = _CITATION_RE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(evidence) else "", text)
    return SynthesizedAnswer(text=text, generator=f"llm:{model}")


def answer_mode() -> str:
    """Return the configured answer mode: ``extractive`` (default) or ``llm``."""
    mode = (os.getenv("ANSWER_MODE") or "extractive").strip().lower()
    return mode if mode in {"extractive", "llm"} else "extractive"


def _default_client_factory() -> Any:
    from src.config import load_llm_config
    from src.llm_client import OpenAICompatibleClient

    return OpenAICompatibleClient(load_llm_config())


def synthesize_answer(
    question: str,
    evidence: Sequence[Dict[str, Any]],
    mode: Optional[str] = None,
    embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    client_factory: Optional[Callable[[], Any]] = None,
) -> SynthesizedAnswer:
    """Produce an answer in the requested mode, falling back to extractive on LLM failure."""
    if (mode or answer_mode()) == "llm":
        try:
            client = (client_factory or _default_client_factory)()
            return llm_answer(question, evidence, client)
        except Exception as err:  # never let an LLM outage break the answer
            reason = type(err).__name__
            logger.warning("LLM answer generation failed (%s); using extractive answer instead.", reason)
            fallback = extractive_answer(question, evidence, embed_fn)
            fallback.note = f"LLM unavailable ({reason}); showing an extractive answer instead."
            return fallback
    return extractive_answer(question, evidence, embed_fn)


# ---------------------------------------------------------------------------
# End-to-end orchestration
# ---------------------------------------------------------------------------

def _renumber_citations(text: str, used: Sequence[int]) -> str:
    mapping = {old: new for new, old in enumerate(used, start=1)}
    return _CITATION_RE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "", text)


def format_source(index: int, chunk: Dict[str, Any], highlights: Sequence[str]) -> Dict[str, Any]:
    """Shape one cited chunk for the API / UI."""
    meta = chunk.get("metadata", {})
    title = meta.get("document_title") or meta.get("source") or "Document"
    return {
        "id": f"source-{index}",
        "label": f"[{index}]",
        "source": meta.get("source") or title,
        "document": title,
        "title": title,
        "filename": meta.get("source_file") or meta.get("source"),
        "doc_id": meta.get("doc_id"),
        "chunk_id": chunk.get("chunk_id"),
        "section": meta.get("section"),
        "page_start": meta.get("page_start"),
        "page_end": meta.get("page_end"),
        "score": chunk.get("score"),
        "semantic_score": chunk.get("semantic_score"),
        "keyword_score": chunk.get("keyword_score"),
        "text": _strip_section_tag(str(chunk.get("text", ""))),
        "highlights": list(highlights),
    }


def unknown_named_terms(question: str, knows_word: Callable[[str], bool]) -> List[str]:
    """Return capitalised names/acronyms in the question that no indexed document contains.

    Sentence-initial words and stop words are ignored. "How many dengue cases were
    reported in Kerala last month?" returns ["Kerala"] when no document mentions Kerala:
    retrieval would happily match the global dengue statistics, but they do not
    answer a question about Kerala.
    """
    missing: List[str] = []
    for sentence in re.split(r"[.!?]+\s*", question):
        words = re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", sentence)
        for word in words[1:]:
            if not (word[0].isupper() and word != "I"):
                continue
            parts = [part for part in re.split(r"[-']", word) if part and part.lower() not in {"s"}]
            if all(part.lower() in STOP_WORDS for part in parts):
                continue
            if not all(knows_word(part) for part in parts if part.lower() not in STOP_WORDS):
                if word not in missing:
                    missing.append(word)
    return missing


def _quoted_list(words: Sequence[str]) -> str:
    quoted = [f"“{word}”" for word in words]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + f" or {quoted[-1]}"


def _refusal(message: str, reason: str, top_score: float, extra: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "answer": message,
        "sources": [],
        "status": STATUS_REFUSED,
        "metadata": {
            "is_refused": True,
            "refusal_reason": reason,
            "top_score": round(top_score, 4),
            "threshold": MIN_EVIDENCE_SCORE,
            "chunks_used": 0,
            **extra,
        },
    }


def answer_question(
    kb: Any,
    question: str,
    mode: Optional[str] = None,
    client_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Answer a question from the knowledge base with guardrails and citations.

    Returns:
        ``{"answer", "sources", "status", "metadata"}``, the same contract used
        by ``POST /query`` and the streaming endpoint.
    """
    started = time.perf_counter()
    results = kb.search(question, k=6)  # initialises the knowledge base if needed
    stats = kb.stats()
    retrieval_ms = round((time.perf_counter() - started) * 1000)
    common = {
        "retrieval_ms": retrieval_ms,
        "embedding_backend": stats.get("embedding_backend"),
        "mode": mode or answer_mode(),
    }

    if stats.get("documents", 0) == 0:
        return _refusal(REFUSAL_EMPTY_KB, "empty_knowledge_base", 0.0, common)

    decision = select_evidence(results)
    if not decision.answerable:
        return _refusal(REFUSAL_NOT_FOUND, decision.reason, decision.top_score, common)

    # A question that names something the documents never mention (a place, drug or
    # organisation) is not answered by a merely similar passage. Very strong matches
    # are exempt so an incidental name (e.g. the asker's own) does not block an answer.
    knows_word = getattr(kb, "knows_word", None)
    if callable(knows_word) and decision.top_score < CONFIDENT_MATCH_SCORE:
        missing = unknown_named_terms(question, knows_word)
        if missing:
            message = (
                f"The indexed documents don't mention {_quoted_list(missing)}, so I can't answer this reliably. "
                "Try rephrasing, or upload a document that covers it."
            )
            refusal = _refusal(message, "unknown_terms", decision.top_score, common)
            refusal["metadata"]["unknown_terms"] = missing
            return refusal

    embedder = kb.embedder
    embed_fn = embedder.embed if getattr(embedder, "semantic", False) else None
    generation_started = time.perf_counter()
    synthesized = synthesize_answer(question, decision.evidence, mode, embed_fn, client_factory)
    generation_ms = round((time.perf_counter() - generation_started) * 1000)
    common.update({"generator": synthesized.generator, "generation_ms": generation_ms})
    if synthesized.note:
        common["note"] = synthesized.note

    if synthesized.refused:
        return _refusal(REFUSAL_NOT_FOUND, "no_supporting_statement", decision.top_score, common)

    cited = [int(value) for value in _CITATION_RE.findall(synthesized.text)]
    used = list(dict.fromkeys(i for i in cited if 1 <= i <= len(decision.evidence))) or list(
        range(1, len(decision.evidence) + 1)
    )
    answer_text = _renumber_citations(synthesized.text, used) if cited else synthesized.text
    sources = [
        format_source(new_index, decision.evidence[old_index - 1], synthesized.highlights.get(old_index, []))
        for new_index, old_index in enumerate(used, start=1)
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "status": STATUS_ANSWERED,
        "metadata": {
            "is_refused": False,
            "top_score": round(decision.top_score, 4),
            "threshold": MIN_EVIDENCE_SCORE,
            "chunks_used": len(sources),
            "notice": SAFETY_NOTICE,
            **common,
        },
    }
