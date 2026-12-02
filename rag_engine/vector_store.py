"""Shared helpers: Qdrant client + embedding model."""
from functools import lru_cache

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import QDRANT_URL, QDRANT_PATH, EMBEDDING_MODEL


def get_client() -> QdrantClient:
    """Qdrant container if QDRANT_URL is set, local on-disk database otherwise."""
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL)
    return QdrantClient(path=str(QDRANT_PATH))


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)
