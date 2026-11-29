"""Persistent runtime knowledge base for the FieldSure AI API.

This is the retrieval layer used by the production server (``src.server:app``).
It owns the complete document lifecycle:

    upload -> extract text (per page for PDFs) -> restore structure -> clean
           -> token-aware structural chunking -> tag metadata -> embed -> index

and exposes listing, duplicate detection, deletion and hybrid search.

Storage layout (default ``data/knowledge_base/``, override ``KNOWLEDGE_BASE_DIR``)::

    documents/<doc_id>/<original filename>   original uploaded files (source of truth)
    manifest.json                           document registry
    chroma/                                 ChromaDB index, one collection per embedding backend

Because originals are kept, the vector index can always be rebuilt: on start-up
any document missing from the active collection (for example after switching
``EMBEDDING_BACKEND``) is re-indexed automatically.

Hybrid search combines two signals for every candidate chunk:
    * semantic similarity: cosine similarity between query and chunk embeddings
      (ChromaDB nearest-neighbour search);
    * keyword coverage: IDF-weighted share of the question's content terms that
      appear in the chunk (exact terms such as drug or place names matter).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.document_upload import (
    MAX_UPLOAD_SIZE,
    SUPPORTED_EXTENSIONS,
    clean,
    load_text,
    token_chunks_with_sections,
)
from src.embedding_backend import Embedder, create_embedder
from src.lexical import content_terms, tokenize
from src.text_structure import assign_pages, join_pages, remove_page_furniture, restore_structure
from src.token_cost_estimator import count_tokens
from src.vector_store import ChromaVectorStore

logger = logging.getLogger("fieldsure.knowledge_base")

DEFAULT_ROOT = REPO_ROOT / "data" / "knowledge_base"
COLLECTION_PREFIX = "fieldsure_kb"
DEFAULT_CHUNK_TOKENS = 300
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_TOP_K = 4
EMBED_BATCH_SIZE = 64
MANIFEST_VERSION = 1

# Hybrid score weights (semantic, keyword). With the lexical hashing backend the
# "semantic" score is itself lexical, so both signals are weighted equally.
SEMANTIC_WEIGHTS = (0.65, 0.35)
LEXICAL_WEIGHTS = (0.5, 0.5)


class KnowledgeBaseError(Exception):
    """Base error for knowledge base operations."""


class DocumentNotFoundError(KnowledgeBaseError):
    """Raised when a document ID is not in the knowledge base."""


class DocumentProcessingError(KnowledgeBaseError):
    """Raised when a document cannot be turned into searchable text (user-facing message)."""


@dataclass
class DocumentRecord:
    """Registry entry for one indexed document."""

    doc_id: str
    filename: str
    title: str
    file_type: str
    size_bytes: int
    pages: Optional[int]
    chunks: int
    content_hash: str
    uploaded_at: str
    stored_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentRecord":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class IngestResult:
    """Outcome of adding a document."""

    status: str  # "indexed" | "duplicate" | "updated"
    document: DocumentRecord
    message: str
    replaced: Optional[DocumentRecord] = None


@dataclass
class ExtractedDocument:
    """Plain text extracted from an uploaded file."""

    text: str
    pages: Optional[int] = None
    title: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Extraction & chunking (pure functions, unit-testable without a database)
# ---------------------------------------------------------------------------

def extract_document(path: Path) -> ExtractedDocument:
    """Extract text from a stored PDF, Markdown or plain-text document.

    PDFs are read page by page; page furniture is removed, page boundaries are
    recorded as markers and paragraph/heading structure is restored.

    Raises:
        DocumentProcessingError: With a user-facing explanation when the file
            is corrupted, encrypted, image-only or contains no text.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{suffix}'. Supported formats: PDF, Markdown (.md), plain text (.txt)."
        )

    if suffix != ".pdf":
        try:
            return ExtractedDocument(text=load_text(path))
        except ValueError as err:
            raise DocumentProcessingError("The document is empty or contains no readable text.") from err

    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise DocumentProcessingError("This PDF is password-protected. Remove the password and upload it again.")
            except DocumentProcessingError:
                raise
            except Exception as err:
                raise DocumentProcessingError(
                    "This PDF is password-protected. Remove the password and upload it again."
                ) from err
        raw_pages = [(page.extract_text() or "") for page in reader.pages]
        metadata_title = None
        try:
            metadata_title = reader.metadata.title if reader.metadata else None
        except Exception:
            metadata_title = None
    except DocumentProcessingError:
        raise
    except Exception as err:
        raise DocumentProcessingError("This PDF could not be read. It may be corrupted.") from err

    if not any(page.strip() for page in raw_pages):
        raise DocumentProcessingError(
            "No selectable text was found in this PDF. Scanned or image-only PDFs need OCR before upload."
        )

    text = restore_structure(join_pages(remove_page_furniture(raw_pages)))
    return ExtractedDocument(text=text, pages=len(raw_pages), title=metadata_title)


def detect_title(extracted: ExtractedDocument, filename: str) -> str:
    """Choose a human-readable document title (PDF metadata, first heading, or filename)."""
    candidate = (extracted.title or "").strip()
    lowered = candidate.lower()
    if candidate and len(candidate) > 3 and not lowered.startswith(("untitled", "microsoft word")) \
            and not lowered.endswith((".pdf", ".doc", ".docx")):
        return candidate[:140]

    for line in extracted.text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("[[page:"):
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()[:140]
        break

    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return " ".join(word.capitalize() if word.islower() else word for word in stem.split()) or filename


def _strip_section_tag(text: str) -> str:
    """Remove the ``[Section: ...]`` prefix the structural chunker adds."""
    stripped = text.lstrip()
    if stripped.startswith("[Section:"):
        end = stripped.find("]")
        if end != -1:
            return stripped[end + 1:].lstrip()
    return stripped


def _heading_before(text: str, position: int) -> Optional[str]:
    """Return the nearest Markdown heading line that starts before ``position``."""
    for line in reversed(text[:max(position, 0)].splitlines()):
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None
    return None


def build_chunks(
    doc_id: str,
    filename: str,
    title: str,
    text: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Clean, chunk and tag a document's text.

    Returns:
        Chunk dictionaries ``{"chunk_id", "text", "metadata"}`` where ``text``
        keeps the ``[Section: ...]`` prefix (useful context for embeddings) and
        metadata carries document, section and page provenance.
    """
    cleaned = clean(text)
    pairs = token_chunks_with_sections(cleaned, chunk_size=chunk_tokens, overlap=chunk_overlap)
    paged = assign_pages([chunk_text for chunk_text, _ in pairs])

    chunks: List[Dict[str, Any]] = []
    cursor = 0
    for (_, heading), (chunk_text, page_start, page_end) in zip(pairs, paged):
        body = _strip_section_tag(chunk_text)
        if heading and heading.endswith(":"):
            # The structural splitter treats short lines ending in ":" as headings. Those are
            # list lead-ins ("Key steps include:"): keep them in the body and cite the real
            # Markdown heading that precedes the lead-in in the cleaned text.
            body = f"{heading}\n{body}"
            position = cleaned.find(heading, cursor)
            if position != -1:
                cursor = position + len(heading)
            heading = _heading_before(cleaned, position if position != -1 else cursor)
            chunk_text = f"[Section: {heading}]\n{body}" if heading else body
        if len(body.strip()) < 15:
            continue  # heading-only or marker-only fragments add noise, not evidence
        index = len(chunks)
        metadata: Dict[str, Any] = {
            "doc_id": doc_id,
            "source": filename,
            "source_file": filename,
            "document_title": title,
            "section": heading,
            "section_heading": heading,
            "chunk_index": index,
            "page_start": page_start,
            "page_end": page_end,
            "token_count": count_tokens(chunk_text),
        }
        chunks.append({"chunk_id": f"{doc_id}-{index:04d}", "text": chunk_text, "metadata": metadata})
    return chunks


def passage_text(chunk: Dict[str, Any]) -> str:
    """Return a chunk's display text (without the internal section prefix)."""
    return _strip_section_tag(str(chunk.get("text", "")))


# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------

def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


class KnowledgeBase:
    """Document registry + ChromaDB vector index + in-memory keyword index."""

    def __init__(
        self,
        root: Path,
        embedding_backend: Optional[str] = None,
        model_dir: Optional[Path] = None,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.root = Path(root)
        self.chunk_tokens = chunk_tokens
        self.chunk_overlap = chunk_overlap
        self._backend_name = embedding_backend
        self._model_dir = model_dir
        self._embedder: Optional[Embedder] = embedder
        self._store: Optional[ChromaVectorStore] = None
        self._documents: Dict[str, DocumentRecord] = {}
        self._chunks: Dict[str, Dict[str, Any]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._vocabulary: Counter[str] = Counter()
        self._lock = threading.RLock()
        self._ready = False
        self._init_error: Optional[str] = None

    @classmethod
    def from_env(cls) -> "KnowledgeBase":
        """Build a (not yet initialised) knowledge base from environment settings."""
        root = Path(os.getenv("KNOWLEDGE_BASE_DIR") or DEFAULT_ROOT)
        if not root.is_absolute():
            root = REPO_ROOT / root  # independent of the directory uvicorn is started from
        return cls(
            root=root,
            embedding_backend=os.getenv("EMBEDDING_BACKEND"),
            chunk_tokens=_int_env("KB_CHUNK_TOKENS", DEFAULT_CHUNK_TOKENS),
            chunk_overlap=_int_env("KB_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        )

    # -- paths ---------------------------------------------------------------
    @property
    def documents_dir(self) -> Path:
        return self.root / "documents"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def chroma_dir(self) -> Path:
        return self.root / "chroma"

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def embedder(self) -> Embedder:
        self._ensure_ready()
        assert self._embedder is not None
        return self._embedder

    # -- lifecycle -----------------------------------------------------------
    def initialize(self) -> None:
        """Open storage, load the embedding model and reconcile the index (idempotent)."""
        with self._lock:
            if self._ready:
                return
            try:
                self.documents_dir.mkdir(parents=True, exist_ok=True)
                if self._embedder is None:
                    self._embedder = create_embedder(self._backend_name, self._model_dir)
                self._store = ChromaVectorStore(
                    self.chroma_dir, collection_name=f"{COLLECTION_PREFIX}_{self._embedder.name}"
                )
                self._documents = self._load_manifest()
                self._reconcile()
                self._rebuild_keyword_index()
                self._ready = True
                self._init_error = None
                logger.info(
                    "Knowledge base ready: %d documents, %d chunks, embeddings=%s",
                    len(self._documents), len(self._chunks), self._embedder.name,
                )
            except Exception as err:
                self._init_error = str(err)
                logger.error("Knowledge base failed to initialise: %s", err)
                raise KnowledgeBaseError(f"Knowledge base failed to initialise: {err}") from err

    def _ensure_ready(self) -> None:
        if not self._ready:
            self.initialize()

    def _load_manifest(self) -> Dict[str, DocumentRecord]:
        if not self.manifest_path.is_file():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            records = [DocumentRecord.from_dict(item) for item in data.get("documents", [])]
        except (json.JSONDecodeError, TypeError, ValueError) as err:
            raise KnowledgeBaseError(f"manifest.json is unreadable: {err}") from err
        return {record.doc_id: record for record in records}

    def _save_manifest(self) -> None:
        payload = {
            "version": MANIFEST_VERSION,
            "documents": [record.to_dict() for record in self._documents.values()],
        }
        temp_path = self.manifest_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(self.manifest_path)

    def _reconcile(self) -> None:
        """Make the vector collection match the manifest (re-index or prune as needed)."""
        assert self._store is not None
        changed = False
        indexed_ids = {record["metadata"].get("doc_id") for record in self._store.all_records()}

        for record in list(self._documents.values()):
            stored = self.root / record.stored_path
            if not stored.is_file():
                logger.warning("Stored file for '%s' is missing; removing it from the registry.", record.filename)
                self._documents.pop(record.doc_id, None)
                changed = True
                continue
            if record.doc_id not in indexed_ids:
                logger.info("Re-indexing '%s' for the '%s' embedding backend.", record.filename, self._embedder.name)
                chunks, _, _ = self._process_file(record.doc_id, stored, record.filename)
                self._index_chunks(chunks)
                record.chunks = len(chunks)
                changed = True

        for orphan in indexed_ids - set(self._documents):
            if orphan:
                self._store.delete_where({"doc_id": orphan})
        if changed:
            self._save_manifest()

    # -- keyword index -------------------------------------------------------
    @staticmethod
    def _chunk_terms(chunk: Dict[str, Any]) -> set[str]:
        metadata = chunk.get("metadata", {})
        context = " ".join(
            str(value) for value in (metadata.get("document_title"), metadata.get("section_heading")) if value
        )
        return content_terms(f"{chunk.get('text', '')} {context}")

    def _rebuild_keyword_index(self) -> None:
        assert self._store is not None
        self._chunks = {}
        self._doc_freq = Counter()
        self._vocabulary = Counter()
        self._add_to_keyword_index(self._store.all_records())

    def _add_to_keyword_index(self, chunks: Sequence[Dict[str, Any]]) -> None:
        for chunk in chunks:
            terms = self._chunk_terms(chunk)
            metadata = dict(chunk.get("metadata", {}))
            words = set(tokenize(f"{chunk['text']} {metadata.get('document_title') or ''}"))
            self._chunks[chunk["chunk_id"]] = {
                "text": chunk["text"],
                "metadata": metadata,
                "terms": terms,
                "words": words,
            }
            self._doc_freq.update(terms)
            self._vocabulary.update(words)

    def _remove_from_keyword_index(self, doc_id: str) -> None:
        for chunk_id in [cid for cid, rec in self._chunks.items() if rec["metadata"].get("doc_id") == doc_id]:
            self._doc_freq.subtract(self._chunks[chunk_id]["terms"])
            self._vocabulary.subtract(self._chunks[chunk_id]["words"])
            del self._chunks[chunk_id]
        self._doc_freq = +self._doc_freq  # drop zero counts
        self._vocabulary = +self._vocabulary

    def knows_word(self, word: str) -> bool:
        """True if the (lower-cased) word appears anywhere in the indexed documents."""
        with self._lock:
            return self._vocabulary.get(word.lower(), 0) > 0

    def _idf(self, term: str) -> float:
        return math.log(1.0 + len(self._chunks) / (self._doc_freq.get(term, 0) + 1.0))

    def _keyword_score(self, query_terms: set[str], chunk_terms: set[str]) -> float:
        if not query_terms:
            return 0.0
        total = sum(self._idf(term) for term in query_terms)
        matched = sum(self._idf(term) for term in query_terms if term in chunk_terms)
        return matched / total if total else 0.0

    # -- processing ----------------------------------------------------------
    def _process_file(self, doc_id: str, path: Path, filename: str) -> tuple[List[Dict[str, Any]], ExtractedDocument, str]:
        extracted = extract_document(path)
        title = detect_title(extracted, filename)
        chunks = build_chunks(doc_id, filename, title, extracted.text, self.chunk_tokens, self.chunk_overlap)
        if not chunks:
            raise DocumentProcessingError("No indexable text was found in this document.")
        return chunks, extracted, title

    def _index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> None:
        assert self._store is not None and self._embedder is not None
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start:start + EMBED_BATCH_SIZE]
            vectors = self._embedder.embed([chunk["text"] for chunk in batch])
            records = [
                {**chunk, "embedding": vector, "vector_dimension": len(vector)}
                for chunk, vector in zip(batch, vectors)
            ]
            self._store.upsert(records)

    # -- public API ----------------------------------------------------------
    def add_document(self, filename: str, content: bytes) -> IngestResult:
        """Store, process and index a document; skip identical re-uploads.

        * Identical content (same SHA-256) -> ``"duplicate"``, nothing re-processed.
        * Same filename, different content -> ``"updated"``, the old version is replaced.
        * Otherwise -> ``"indexed"``.

        Raises:
            DocumentProcessingError: Unsupported, empty, oversized or unreadable file.
        """
        safe_name = Path(filename or "").name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise DocumentProcessingError("The file has no valid name.")
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file type '{suffix or safe_name}'. Supported formats: PDF, Markdown (.md), plain text (.txt)."
            )
        if not content:
            raise DocumentProcessingError("The file is empty.")
        if len(content) > MAX_UPLOAD_SIZE:
            raise DocumentProcessingError(f"The file is larger than the {MAX_UPLOAD_SIZE // (1024 * 1024)} MB limit.")

        content_hash = hashlib.sha256(content).hexdigest()
        doc_id = content_hash[:16]

        with self._lock:
            self._ensure_ready()
            existing = self._documents.get(doc_id)
            if existing is not None:
                return IngestResult(
                    status="duplicate",
                    document=existing,
                    message=f"'{existing.filename}' is already indexed with identical content, so it was not processed again.",
                )

            previous = next(
                (doc for doc in self._documents.values() if doc.filename.lower() == safe_name.lower()),
                None,
            )
            doc_dir = self.documents_dir / doc_id
            doc_dir.mkdir(parents=True, exist_ok=True)
            stored_path = doc_dir / safe_name
            stored_path.write_bytes(content)

            try:
                chunks, extracted, title = self._process_file(doc_id, stored_path, safe_name)
                self._index_chunks(chunks)
            except Exception:
                shutil.rmtree(doc_dir, ignore_errors=True)
                try:
                    assert self._store is not None
                    self._store.delete_where({"doc_id": doc_id})
                except Exception:
                    logger.debug("Cleanup after failed indexing of '%s' skipped.", safe_name)
                raise

            record = DocumentRecord(
                doc_id=doc_id,
                filename=safe_name,
                title=title,
                file_type=suffix.lstrip("."),
                size_bytes=len(content),
                pages=extracted.pages,
                chunks=len(chunks),
                content_hash=content_hash,
                uploaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                stored_path=str(stored_path.relative_to(self.root)),
            )
            self._documents[doc_id] = record
            self._add_to_keyword_index(chunks)
            if previous is not None:
                self._remove_locked(previous.doc_id)
            self._save_manifest()

        if previous is not None:
            return IngestResult(
                status="updated",
                document=record,
                replaced=previous,
                message=f"Replaced the previous version of '{safe_name}' ({record.chunks} chunks indexed).",
            )
        return IngestResult(
            status="indexed",
            document=record,
            message=f"Indexed '{safe_name}' into {record.chunks} searchable chunks.",
        )

    def _remove_locked(self, doc_id: str) -> DocumentRecord:
        assert self._store is not None
        record = self._documents.pop(doc_id)
        self._store.delete_where({"doc_id": doc_id})
        self._remove_from_keyword_index(doc_id)
        shutil.rmtree(self.documents_dir / doc_id, ignore_errors=True)
        return record

    def remove_document(self, doc_id: str) -> DocumentRecord:
        """Delete a document, its stored file and all of its chunks."""
        with self._lock:
            self._ensure_ready()
            if doc_id not in self._documents:
                raise DocumentNotFoundError(f"No document with id '{doc_id}'.")
            record = self._remove_locked(doc_id)
            self._save_manifest()
            return record

    def list_documents(self) -> List[DocumentRecord]:
        """Return indexed documents, newest first."""
        self._ensure_ready()
        with self._lock:
            return sorted(self._documents.values(), key=lambda doc: doc.uploaded_at, reverse=True)

    def stats(self) -> Dict[str, Any]:
        """Cheap status summary for health checks (never triggers initialisation)."""
        with self._lock:
            if self._ready and self._embedder is not None:
                return {
                    "ready": True,
                    "documents": len(self._documents),
                    "chunks": len(self._chunks),
                    "embedding_backend": self._embedder.name,
                    "embedding_description": self._embedder.description,
                    "semantic_search": self._embedder.semantic,
                    "error": None,
                }
        return {
            "ready": False,
            "documents": 0,
            "chunks": 0,
            "embedding_backend": (self._backend_name or "local"),
            "embedding_description": None,
            "semantic_search": None,
            "error": self._init_error,
        }

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Hybrid semantic + keyword search over all indexed chunks.

        Returns:
            Up to ``k`` chunk dictionaries, best first, each with ``score``
            (hybrid), ``semantic_score`` and ``keyword_score`` in ``[0, 1]``.
        """
        if not question or not question.strip():
            return []
        self._ensure_ready()
        assert self._store is not None and self._embedder is not None

        with self._lock:
            if not self._chunks:
                return []
            query_terms = content_terms(question, drop_query_filler=True)
            limit = min(len(self._chunks), max(k * 6, 24))
            query_vector = self._embedder.embed([question])[0]
            semantic = {
                hit["chunk_id"]: max(0.0, float(hit["similarity_score"]))
                for hit in self._store.search(query_vector, limit=limit)
            }
            keyword = {
                chunk_id: self._keyword_score(query_terms, record["terms"])
                for chunk_id, record in self._chunks.items()
            }
            top_keyword = sorted(keyword.items(), key=lambda item: item[1], reverse=True)[:limit]
            candidates = set(semantic) | {chunk_id for chunk_id, score in top_keyword if score > 0}

            w_semantic, w_keyword = SEMANTIC_WEIGHTS if self._embedder.semantic else LEXICAL_WEIGHTS
            results: List[Dict[str, Any]] = []
            for chunk_id in candidates:
                record = self._chunks.get(chunk_id)
                if record is None:
                    continue
                sem_score = semantic.get(chunk_id, 0.0)
                kw_score = keyword.get(chunk_id, 0.0)
                score = round(w_semantic * sem_score + w_keyword * kw_score, 4)
                results.append({
                    "chunk_id": chunk_id,
                    "text": record["text"],
                    "metadata": dict(record["metadata"]),
                    "score": score,
                    "similarity_score": score,
                    "semantic_score": round(sem_score, 4),
                    "keyword_score": round(kw_score, 4),
                })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:k]

    def reset(self) -> None:
        """Delete every document and the index (used by the CLI ``reset`` command)."""
        with self._lock:
            self._ready = False
            self._store = None
            shutil.rmtree(self.root, ignore_errors=True)
            self._documents, self._chunks = {}, {}
            self._doc_freq, self._vocabulary = Counter(), Counter()


# ---------------------------------------------------------------------------
# Command-line interface (pre-index demo documents, inspect retrieval)
# ---------------------------------------------------------------------------

def _print_result_rows(results: Sequence[Dict[str, Any]]) -> None:
    for rank, item in enumerate(results, start=1):
        meta = item["metadata"]
        pages = meta.get("page_start")
        page_label = f" p.{pages}" if pages else ""
        print(
            f"  {rank}. {item['score']:.3f}  (semantic {item['semantic_score']:.3f}, keyword {item['keyword_score']:.3f})"
            f"  {meta.get('document_title')} › {meta.get('section') or '—'}{page_label}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: ingest/list/remove documents, test search, ask questions, warm up or reset."""
    parser = argparse.ArgumentParser(description="FieldSure AI knowledge base tools")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Index one or more documents (PDF, .md, .txt) or folders")
    ingest.add_argument("paths", nargs="+", type=Path)
    sub.add_parser("list", help="List indexed documents")
    remove = sub.add_parser("remove", help="Remove a document by id")
    remove.add_argument("doc_id")
    search = sub.add_parser("search", help="Show hybrid retrieval scores for a question")
    search.add_argument("question")
    search.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    ask = sub.add_parser("ask", help="Answer a question end-to-end (retrieval + guardrail + answer)")
    ask.add_argument("question")
    sub.add_parser("warmup", help="Download/load the embedding model ahead of a demo")
    reset = sub.add_parser("reset", help="Delete all indexed documents and the vector index")
    reset.add_argument("--yes", action="store_true", help="Confirm deletion")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    kb = KnowledgeBase.from_env()

    try:
        if args.command == "reset":
            if not args.yes:
                print(f"This deletes everything under {kb.root}. Re-run with --yes to confirm.")
                return 1
            kb.reset()
            print(f"Knowledge base cleared: {kb.root}")
            return 0

        kb.initialize()
        stats = kb.stats()
        print(f"Knowledge base: {kb.root}  ·  embeddings: {stats['embedding_description']}")

        if args.command == "warmup":
            print("Embedding model is ready.")
        elif args.command == "ingest":
            files: List[Path] = []
            for path in args.paths:
                if path.is_dir():
                    files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS))
                else:
                    files.append(path)
            for path in files:
                try:
                    result = kb.add_document(path.name, path.read_bytes())
                    print(f"  [{result.status}] {path.name}: {result.document.chunks} chunks — {result.document.title}")
                except (DocumentProcessingError, OSError) as err:
                    print(f"  [failed] {path.name}: {err}")
        elif args.command == "list":
            documents = kb.list_documents()
            if not documents:
                print("  (no documents indexed)")
            for doc in documents:
                pages = f"{doc.pages} pages, " if doc.pages else ""
                print(f"  {doc.doc_id}  {doc.filename}  ({pages}{doc.chunks} chunks)  {doc.title}")
        elif args.command == "remove":
            record = kb.remove_document(args.doc_id)
            print(f"  Removed {record.filename}")
        elif args.command == "search":
            _print_result_rows(kb.search(args.question, k=args.k))
        elif args.command == "ask":
            from src.answer_synthesis import answer_question

            result = answer_question(kb, args.question)
            print(f"\nStatus: {result['status']}  ·  generator: {result['metadata'].get('generator')}")
            print(f"\n{result['answer']}\n")
            for source in result["sources"]:
                print(f"  {source['label']} {source['title']} › {source.get('section') or '—'}  (score {source['score']:.3f})")
    except KnowledgeBaseError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
