"""Tests for the persistent runtime knowledge base (src/knowledge_base.py).

Uses the deterministic hashing embedder so tests are fast and need no model download.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

from src.embedding_backend import HashingEmbedder
from src.knowledge_base import (
    DocumentNotFoundError,
    DocumentProcessingError,
    KnowledgeBase,
    build_chunks,
    extract_document,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_PDF = REPO_ROOT / "demo-documents" / "01_dengue_prevention_and_control.pdf"

GUIDE_MD = b"""# Cholera Field Guide

## Safe drinking water
Boil drinking water or treat it with chlorine before use. Store treated water in a clean covered container.

## Handwashing
Wash hands with soap after using the toilet and before preparing food.
"""


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    base = KnowledgeBase(tmp_path / "kb", embedder=HashingEmbedder())
    base.initialize()
    return base


def test_build_chunks_keeps_section_headings_and_provenance() -> None:
    chunks = build_chunks("doc1", "guide.md", "Cholera Field Guide", GUIDE_MD.decode())
    sections = [chunk["metadata"]["section"] for chunk in chunks]
    assert "Safe drinking water" in sections and "Handwashing" in sections
    assert chunks[0]["chunk_id"] == "doc1-0000"
    assert all(chunk["metadata"]["doc_id"] == "doc1" for chunk in chunks)


def test_list_lead_in_is_not_treated_as_a_section() -> None:
    text = "# Guide\n\n## How to wash hands\n\nFollow these steps:\n- Wet your hands.\n- Scrub for 20 seconds.\n"
    chunks = build_chunks("d", "g.md", "Guide", text)
    assert chunks[-1]["metadata"]["section"] == "How to wash hands"
    assert "Follow these steps:" in chunks[-1]["text"]


def test_add_document_indexes_and_lists(kb: KnowledgeBase) -> None:
    result = kb.add_document("cholera.md", GUIDE_MD)
    assert result.status == "indexed"
    assert result.document.chunks >= 2
    assert [doc.filename for doc in kb.list_documents()] == ["cholera.md"]
    assert kb.stats()["documents"] == 1 and kb.stats()["chunks"] == result.document.chunks


def test_identical_reupload_is_skipped_as_duplicate(kb: KnowledgeBase) -> None:
    first = kb.add_document("cholera.md", GUIDE_MD)
    again = kb.add_document("renamed-copy.md", GUIDE_MD)
    assert again.status == "duplicate"
    assert again.document.doc_id == first.document.doc_id
    assert len(kb.list_documents()) == 1
    assert kb.stats()["chunks"] == first.document.chunks


def test_same_filename_new_content_replaces_old_version(kb: KnowledgeBase) -> None:
    first = kb.add_document("cholera.md", GUIDE_MD)
    updated = kb.add_document("cholera.md", GUIDE_MD + b"\n## Reporting\nReport suspected cholera cases the same day.\n")
    assert updated.status == "updated"
    assert updated.replaced is not None and updated.replaced.doc_id == first.document.doc_id
    documents = kb.list_documents()
    assert len(documents) == 1 and documents[0].doc_id == updated.document.doc_id
    assert not (kb.documents_dir / first.document.doc_id).exists()


def test_remove_document_deletes_chunks_and_files(kb: KnowledgeBase) -> None:
    result = kb.add_document("cholera.md", GUIDE_MD)
    kb.remove_document(result.document.doc_id)
    assert kb.list_documents() == []
    assert kb.stats()["chunks"] == 0
    assert kb.search("chlorine drinking water") == []
    with pytest.raises(DocumentNotFoundError):
        kb.remove_document(result.document.doc_id)


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("notes.exe", b"binary", "Unsupported file type"),
        ("empty.md", b"", "empty"),
        ("../../etc/passwd", b"text", "Unsupported file type"),
    ],
)
def test_invalid_uploads_are_rejected(kb: KnowledgeBase, filename: str, content: bytes, message: str) -> None:
    with pytest.raises(DocumentProcessingError, match=message):
        kb.add_document(filename, content)
    assert kb.list_documents() == []


def test_image_only_pdf_is_rejected_with_clear_message(kb: KnowledgeBase) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentProcessingError, match="No selectable text"):
        kb.add_document("scan.pdf", buffer.getvalue())
    assert list(kb.documents_dir.iterdir()) == []


def test_search_returns_hybrid_scores_best_first(kb: KnowledgeBase) -> None:
    kb.add_document("cholera.md", GUIDE_MD)
    results = kb.search("How should drinking water be treated with chlorine?", k=3)
    assert results, "expected at least one result"
    top = results[0]
    assert top["metadata"]["section"] == "Safe drinking water"
    assert 0.0 <= top["score"] <= 1.0
    assert {"semantic_score", "keyword_score"} <= top.keys()
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)


def test_documents_persist_across_restarts(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    first = KnowledgeBase(root, embedder=HashingEmbedder())
    first.add_document("cholera.md", GUIDE_MD)

    restarted = KnowledgeBase(root, embedder=HashingEmbedder())
    restarted.initialize()
    assert [doc.filename for doc in restarted.list_documents()] == ["cholera.md"]
    assert restarted.search("chlorine drinking water")[0]["metadata"]["source"] == "cholera.md"


def test_missing_vector_index_is_rebuilt_from_stored_files(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    first = KnowledgeBase(root, embedder=HashingEmbedder())
    first.add_document("cholera.md", GUIDE_MD)
    first._store.client.delete_collection(first._store.collection.name)  # simulate a lost/switched index

    restarted = KnowledgeBase(root, embedder=HashingEmbedder())
    restarted.initialize()
    assert restarted.stats()["chunks"] >= 2
    assert restarted.search("soap toilet handwashing")


def test_demo_pdf_extraction_recovers_sections_and_pages() -> None:
    if not DEMO_PDF.is_file():
        pytest.skip("demo PDF not built")
    extracted = extract_document(DEMO_PDF)
    assert extracted.pages and extracted.pages >= 2
    assert extracted.title == "Dengue Awareness and Prevention for Field Teams"
    chunks = build_chunks("demo", DEMO_PDF.name, extracted.title, extracted.text)
    by_section = {chunk["metadata"]["section"]: chunk for chunk in chunks}
    warning = by_section["Warning signs of severe dengue"]
    assert "- Severe abdominal pain." in warning["text"]
    assert warning["metadata"]["page_start"] == 1
    assert by_section["Dengue vaccine"]["metadata"]["page_start"] == 2
