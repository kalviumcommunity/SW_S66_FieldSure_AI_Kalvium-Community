"""API tests for knowledge-base (server) mode: create_app(knowledge_base=...)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend_api import create_app
from src.document_upload import tag_chunks, token_chunks_with_sections
from src.embedding_backend import HashingEmbedder
from src.knowledge_base import KnowledgeBase

POLICY_MD = b"""# Cold Chain Policy

## Remote field protocol
Cold chain units must keep vaccines between 2 and 8 degrees Celsius at all times during remote field work.

## Excursion reporting
Report any temperature excursion to the regional coordinator within 30 minutes.
"""


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    kb = KnowledgeBase(tmp_path / "kb", embedder=HashingEmbedder())
    return TestClient(create_app(knowledge_base=kb))


def _upload(client: TestClient, name: str = "policy.md", content: bytes = POLICY_MD):
    return client.post("/documents", files={"file": (name, content, "text/markdown")})


def test_health_reports_knowledge_base_status(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "healthy"
    assert data["answer_mode"] == "extractive"
    assert "documents" in data["knowledge_base"]


def test_upload_list_duplicate_and_delete_flow(client: TestClient) -> None:
    first = _upload(client)
    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "indexed" and body["summary"]["chunks"] >= 2
    doc_id = body["document"]["doc_id"]

    duplicate = _upload(client, name="policy-copy.md")
    assert duplicate.json()["status"] == "duplicate"
    assert duplicate.json()["summary"]["indexed"] == 0

    listing = client.get("/documents").json()
    assert [doc["doc_id"] for doc in listing["documents"]] == [doc_id]
    assert listing["knowledge_base"]["documents"] == 1

    assert client.delete(f"/documents/{doc_id}").json()["status"] == "deleted"
    assert client.get("/documents").json()["documents"] == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404


@pytest.mark.parametrize(
    ("name", "content", "status_code"),
    [("script.py", b"print('x')", 415), ("empty.md", b"", 400), ("broken.pdf", b"%PDF-1.4 not really", 422)],
)
def test_upload_errors_have_clear_status_codes(client: TestClient, name: str, content: bytes, status_code: int) -> None:
    response = _upload(client, name=name, content=content)
    assert response.status_code == status_code
    assert response.json()["detail"]


def test_query_answers_from_uploaded_document_with_citations(client: TestClient) -> None:
    before = client.post("/query", json={"question": "What temperature must cold chain units keep vaccines at?"}).json()
    assert before["status"] == "refused_weak_context"
    assert before["metadata"]["refusal_reason"] == "empty_knowledge_base"

    _upload(client)
    after = client.post("/query", json={"question": "What temperature must cold chain units keep vaccines at?"}).json()
    assert after["status"] == "answered"
    assert after["sources"][0]["filename"] == "policy.md"
    assert after["sources"][0]["section"] == "Remote field protocol"
    assert after["sources"][0]["text"] and after["sources"][0]["highlights"]
    assert "[1]" in after["answer"]


def test_stream_emits_citations_then_tokens_then_done(client: TestClient) -> None:
    _upload(client)
    with client.stream("POST", "/query/stream", json={"question": "How fast must temperature excursions be reported?"}) as response:
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "citations" and events[0]["status"] == "answered"
    assert events[-1]["type"] == "done"
    streamed = "".join(event["text"] for event in events if event["type"] == "token")
    assert "30 minutes" in streamed


def test_stream_refusal_for_out_of_scope_question(client: TestClient) -> None:
    _upload(client)
    with client.stream("POST", "/query/stream", json={"question": "Who won the 2022 FIFA World Cup?"}) as response:
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "citations" and events[0]["sources"] == []
    assert events[0]["status"] == "refused_weak_context"
    assert events[-1]["type"] == "done"


def test_validation_errors_still_return_422(client: TestClient) -> None:
    assert client.post("/query", json={"question": "hi"}).status_code == 422
    assert client.post("/query/stream", json={"question": "   "}).status_code == 422


def test_legacy_upload_chunking_keeps_real_section_headings() -> None:
    """Regression: token_chunks used to call the splitter with a wrong argument and silently
    fall back to paragraph splitting, labelling every chunk 'Section N'."""
    text = POLICY_MD.decode()
    pairs = token_chunks_with_sections(text, chunk_size=200, overlap=20)
    headings = [heading for _, heading in pairs]
    assert "Remote field protocol" in headings and "Excursion reporting" in headings
    tagged = tag_chunks("policy.md", [t for t, _ in pairs], sections=headings)
    assert {chunk["metadata"]["section"] for chunk in tagged} >= {"Remote field protocol", "Excursion reporting"}
