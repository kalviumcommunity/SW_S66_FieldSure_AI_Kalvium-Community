"""Shared pytest configuration: keep the test suite hermetic.

Several modules call ``load_dotenv()`` at import time. Without isolation, the
developer's real ``.env`` (API keys, model names, vector DB settings) leaks into
tests, which then make live network calls and fail depending on whose machine
runs them. Runtime document storage must also never touch the real ``uploads/``
or knowledge-base folders.

This module runs before any test module imports ``src``, so the environment is
fixed up before configuration is read.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# 1. Never read the developer's .env during tests (python-dotenv >= 1.1 honours this).
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

# 2. Drop credentials/config that may already be exported in the developer's shell.
for _key in (
    "API_KEY",
    "OPENAI_API_KEY",
    "API_BASE_URL",
    "CHAT_MODEL",
    "EMBEDDING_MODEL",
    "VECTOR_DB_PATH",
    "VECTOR_DB_URL",
    "VECTOR_DB_COLLECTION",
    "COLLECTION_NAME",
    "ANSWER_MODE",
    "EMBEDDING_BACKEND",
):
    os.environ.pop(_key, None)

# 3. Route runtime document storage to a throwaway directory.
_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="fieldsure-tests-"))
os.environ["UPLOAD_DIR"] = str(_TEST_STORAGE / "uploads")
os.environ["KNOWLEDGE_BASE_DIR"] = str(_TEST_STORAGE / "knowledge_base")
