"""Shared fixtures: an offline embedder and an in-memory Qdrant (no model download, no server)."""
import hashlib
import re

import numpy as np
import pytest
from qdrant_client import QdrantClient

import ingest
import retriever
from config import VECTOR_SIZE


class FakeEmbedder:
    """Hashed bag-of-words: texts that share words get similar vectors."""

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        rows = []
        for text in ([texts] if single else texts):
            vec = np.zeros(VECTOR_SIZE, dtype=np.float32)
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % VECTOR_SIZE] += 1
            norm = np.linalg.norm(vec)
            rows.append(vec / norm if norm else vec)
        return rows[0] if single else np.array(rows)


class _KeepOpen:
    """Wraps the in-memory client so ingest's close() does not wipe the data."""

    def __init__(self, client):
        self._client = client

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._client, name)


@pytest.fixture
def fake_index(monkeypatch, tmp_path):
    client = _KeepOpen(QdrantClient(":memory:"))
    embedder = FakeEmbedder()
    for module in (ingest, retriever):
        monkeypatch.setattr(module, "get_client", lambda: client)
        monkeypatch.setattr(module, "get_embedder", lambda: embedder)
    monkeypatch.setattr(ingest, "CHUNKS_FILE", tmp_path / "chunks.json")
    return client
