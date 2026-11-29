"""Tests for guardrails and grounded answer synthesis (src/answer_synthesis.py)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from src.answer_synthesis import (
    LLM_NOT_FOUND_SENTINEL,
    REFUSAL_EMPTY_KB,
    STATUS_ANSWERED,
    STATUS_REFUSED,
    answer_question,
    extractive_answer,
    select_evidence,
    split_into_units,
    unknown_named_terms,
)
from src.embedding_backend import DEFAULT_MODEL_DIR, HashingEmbedder
from src.knowledge_base import KnowledgeBase, passage_text
from src.llm_client import OpenAICompatibleClient
from src.rag_pipeline import generate_answer

DENGUE_MD = b"""# Dengue Guide

## Warning signs of severe dengue
The symptoms of severe dengue often come after the fever has gone away. WHO lists these symptoms of severe dengue:
- Severe abdominal pain.
- Persistent vomiting.
- Bleeding gums or nose.
People with any of these severe symptoms should seek care immediately.

## Treatment and pain relief
There is no specific treatment for dengue. Pain can be managed with paracetamol. Ibuprofen and aspirin should be avoided because they can increase the risk of bleeding.

## Removing mosquito breeding sites
Once a week, empty and scrub, turn over, cover, or throw out items that hold water.
"""


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    base = KnowledgeBase(tmp_path / "kb", embedder=HashingEmbedder())
    base.add_document("dengue.md", DENGUE_MD)
    return base


def _chunk(score: float, text: str = "Some text.") -> dict:
    return {"chunk_id": f"c{score}", "text": text, "score": score, "metadata": {"section": "S"}}


def test_select_evidence_refuses_below_threshold() -> None:
    decision = select_evidence([_chunk(0.30), _chunk(0.20)], min_score=0.42)
    assert not decision.answerable and decision.reason == "below_threshold" and decision.evidence == []


def test_select_evidence_keeps_only_chunks_close_to_the_best() -> None:
    decision = select_evidence([_chunk(0.80), _chunk(0.70), _chunk(0.50)], min_score=0.42, relative_cutoff=0.8)
    assert decision.answerable
    assert [c["score"] for c in decision.evidence] == [0.80, 0.70]


def test_split_into_units_merges_lead_in_with_list_and_offers_items() -> None:
    passage = "Steps to follow:\n- Wet your hands with clean running water.\n- Scrub your hands for at least 20 seconds."
    units = split_into_units(passage, 1)
    merged = [u for u in units if len(u.highlights) > 1]
    assert merged and merged[0].text.startswith("Steps to follow: Wet your hands")
    assert any(u.text == "Scrub your hands for at least 20 seconds." for u in units)


def test_extractive_answer_cites_sources_and_quotes_verbatim(kb: KnowledgeBase) -> None:
    evidence = select_evidence(kb.search("Should ibuprofen be avoided in dengue?"), min_score=0.1).evidence
    result = extractive_answer("Should ibuprofen be avoided in dengue?", evidence)
    assert "[1]" in result.text
    assert "Ibuprofen and aspirin should be avoided" in result.text
    for index, spans in result.highlights.items():
        passage = passage_text(evidence[index - 1])
        assert all(span in passage for span in spans), "highlights must be exact passage spans"


def test_unknown_named_terms_flags_entities_missing_from_documents() -> None:
    vocabulary = {"dengue", "cases", "reported", "who"}
    known = lambda word: word.lower() in vocabulary  # noqa: E731
    assert unknown_named_terms("How many dengue cases were reported in Kerala last month?", known) == ["Kerala"]
    assert unknown_named_terms("What does WHO say about Dengue?", known) == []
    assert unknown_named_terms("Kerala has cases?", known) == []  # sentence-initial words are ignored


def test_answer_question_on_empty_knowledge_base(tmp_path: Path) -> None:
    empty = KnowledgeBase(tmp_path / "empty", embedder=HashingEmbedder())
    result = answer_question(empty, "What are the warning signs of dengue?")
    assert result["status"] == STATUS_REFUSED
    assert result["answer"] == REFUSAL_EMPTY_KB
    assert result["metadata"]["refusal_reason"] == "empty_knowledge_base"


def test_answer_question_answers_with_renumbered_cited_sources(kb: KnowledgeBase) -> None:
    result = answer_question(kb, "What are the warning signs of severe dengue?")
    assert result["status"] == STATUS_ANSWERED
    assert result["sources"] and result["sources"][0]["label"] == "[1]"
    assert result["sources"][0]["section"] == "Warning signs of severe dengue"
    assert "[1]" in result["answer"]
    assert result["metadata"]["generator"] == "extractive"
    assert result["metadata"]["notice"]


@pytest.mark.parametrize(
    "question",
    ["Who won the 2022 FIFA World Cup?", "Write a Python function to reverse a string."],
)
def test_out_of_scope_questions_are_refused_without_sources(kb: KnowledgeBase, question: str) -> None:
    result = answer_question(kb, question)
    assert result["status"] == STATUS_REFUSED
    assert result["sources"] == []
    assert result["metadata"]["is_refused"] is True


def _fake_client(reply: str):
    return SimpleNamespace(
        config=SimpleNamespace(chat_model="test-model"),
        create_chat_completion=lambda messages, temperature, max_tokens: SimpleNamespace(content=reply),
    )


def test_llm_mode_uses_model_and_drops_invalid_citations(kb: KnowledgeBase) -> None:
    reply = "Seek care immediately for persistent vomiting [1]. Fabricated claim [9]."
    result = answer_question(kb, "What are the warning signs of severe dengue?", mode="llm",
                             client_factory=lambda: _fake_client(reply))
    assert result["status"] == STATUS_ANSWERED
    assert result["metadata"]["generator"] == "llm:test-model"
    assert "[9]" not in result["answer"] and "[1]" in result["answer"]


def test_llm_mode_refusal_sentinel_becomes_safe_refusal(kb: KnowledgeBase) -> None:
    result = answer_question(kb, "What are the warning signs of severe dengue?", mode="llm",
                             client_factory=lambda: _fake_client(LLM_NOT_FOUND_SENTINEL))
    assert result["status"] == STATUS_REFUSED
    assert result["metadata"]["refusal_reason"] == "no_supporting_statement"


def test_llm_failure_falls_back_to_extractive_answer(kb: KnowledgeBase) -> None:
    def broken_factory():
        raise ConnectionError("network down")

    result = answer_question(kb, "What are the warning signs of severe dengue?", mode="llm",
                             client_factory=broken_factory)
    assert result["status"] == STATUS_ANSWERED
    assert result["metadata"]["generator"] == "extractive"
    assert "LLM unavailable" in result["metadata"]["note"]


def test_generate_answer_matches_real_client_signature() -> None:
    """Regression: generate_answer used to pass an unsupported ``model=`` kwarg."""
    client = create_autospec(OpenAICompatibleClient, instance=True)
    client.create_chat_completion.return_value = SimpleNamespace(content="Grounded [1].")
    answer = generate_answer("What is the triage?", "[1] Source: doc.txt\nFever guidelines.", client=client)
    assert answer == "Grounded [1]."


@pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / "onnx" / "model.onnx").is_file(),
    reason="local MiniLM model not downloaded (run: uv run python -m src.knowledge_base warmup)",
)
def test_semantic_backend_answers_paraphrased_question(tmp_path: Path) -> None:
    from src.embedding_backend import MiniLMEmbedder

    semantic_kb = KnowledgeBase(tmp_path / "semantic", embedder=MiniLMEmbedder())
    semantic_kb.add_document("dengue.md", DENGUE_MD)
    result = answer_question(semantic_kb, "Which painkillers are unsafe for someone with dengue?")
    assert result["status"] == STATUS_ANSWERED
    assert "aspirin" in result["answer"].lower()
