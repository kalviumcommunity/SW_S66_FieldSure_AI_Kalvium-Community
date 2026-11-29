"""Production ASGI entry point for FieldSure AI.

Composition root: builds the FastAPI app from ``src.backend_api.create_app`` and
wires in the persistent knowledge base (documents + ChromaDB index + embedding
model). Run it with::

    uv run uvicorn src.server:app --host 127.0.0.1 --port 8001

Nothing heavy happens at import time; the embedding model is loaded and the
index reconciled during application start-up (FastAPI lifespan).
"""

from __future__ import annotations

import logging

from src.backend_api import create_app
from src.knowledge_base import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = create_app(knowledge_base=KnowledgeBase.from_env())
