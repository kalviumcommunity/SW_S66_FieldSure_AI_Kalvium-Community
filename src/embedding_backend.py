"""Embedding backends for the runtime knowledge base.

Two interchangeable backends share one tiny interface (``embed(texts)``):

* ``MiniLMEmbedder`` (``EMBEDDING_BACKEND=local``, default): the
  all-MiniLM-L6-v2 sentence-embedding model that ships with ChromaDB, run
  locally through ONNX Runtime (both are existing ChromaDB dependencies). It
  produces 384-dimensional semantic vectors, so paraphrased questions still
  match. The model (~80 MB) is downloaded once into ``data/models/`` and
  verified by SHA-256; afterwards it works fully offline.
* ``HashingEmbedder`` (``EMBEDDING_BACKEND=hash``): the project's deterministic
  hashed bag-of-words vectors (``rag_pipeline.deterministic_text_embedding``).
  Lexical only, but needs no download. Used automatically if the local model
  cannot be loaded, so the app never fails to start because of embeddings.

No API key is needed for either backend.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Protocol, Sequence

from src.lexical import stem, tokenize
from src.rag_pipeline import deterministic_text_embedding

logger = logging.getLogger("fieldsure.embedding_backend")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = REPO_ROOT / "data" / "models" / "all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Interface every embedding backend implements."""

    name: str
    dimension: int
    semantic: bool
    description: str

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one vector per input text."""
        ...


class HashingEmbedder:
    """Deterministic offline hashed term-frequency vectors (lexical, no download)."""

    name = "hash"
    semantic = False
    description = "Offline hashed bag-of-words vectors (lexical)"

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        # Stem first so word forms match ("excursions"/"excursion", "reported"/"report").
        return [
            deterministic_text_embedding(" ".join(stem(token) for token in tokenize(text)), dimension=self.dimension)
            for text in texts
        ]


class MiniLMEmbedder:
    """Local all-MiniLM-L6-v2 sentence embeddings via ChromaDB's ONNX runtime wrapper."""

    name = "minilm"
    dimension = 384
    semantic = True
    description = "all-MiniLM-L6-v2 sentence embeddings (local ONNX)"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        self._function = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        # Keep the model inside the project (git-ignored data/ folder) instead of ~/.cache.
        self._function.DOWNLOAD_PATH = Path(model_dir or DEFAULT_MODEL_DIR)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._function(list(texts))
        return [[float(value) for value in vector] for vector in vectors]

    def warm_up(self) -> None:
        """Download (first run only) and load the model so the first query is fast."""
        self.embed(["warm up"])


def create_embedder(backend: Optional[str] = None, model_dir: Optional[Path] = None) -> Embedder:
    """Create the configured embedding backend, falling back to hashing on failure.

    Args:
        backend: ``"local"`` (MiniLM, default) or ``"hash"``. Defaults to the
            ``EMBEDDING_BACKEND`` environment variable.
        model_dir: Where the local model is stored (default ``data/models/...``).

    Returns:
        A ready-to-use embedder.

    Raises:
        ValueError: If an unknown backend name is configured.
    """
    choice = (backend or os.getenv("EMBEDDING_BACKEND") or "local").strip().lower()
    if choice in {"hash", "hashing", "offline"}:
        return HashingEmbedder()
    if choice not in {"local", "minilm"}:
        raise ValueError(
            f"Unknown EMBEDDING_BACKEND '{choice}'. Use 'local' (semantic, default) or 'hash' (offline lexical)."
        )

    try:
        embedder = MiniLMEmbedder(model_dir=model_dir)
        embedder.warm_up()
        return embedder
    except Exception as err:  # model download/load failures must not stop the server
        logger.warning(
            "Local semantic embedding model unavailable (%s). "
            "Falling back to offline hashed embeddings; set EMBEDDING_BACKEND=hash to silence this.",
            err,
        )
        return HashingEmbedder()
