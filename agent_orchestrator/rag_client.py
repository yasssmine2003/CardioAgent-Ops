"""Read-only client for the guideline index built by rag_engine/ingest.py.

The orchestrator runs in its own container, so it does not import rag_engine.
The three constants below MUST match rag_engine/config.py, otherwise query
vectors and stored vectors live in different embedding spaces.
"""
import atexit
import os
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

COLLECTION_NAME = "esc_guidelines"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Docker: QDRANT_URL=http://vector-db:6333.  Local dev: read rag_engine's folder.
QDRANT_URL = os.getenv("QDRANT_URL")
LOCAL_QDRANT_PATH = (
    Path(__file__).resolve().parent.parent / "rag_engine" / "qdrant_storage"
)


@lru_cache(maxsize=1)
def _embedder():
    # Imported lazily: loading torch takes seconds and unit tests may mock search().
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    client = (
        QdrantClient(url=QDRANT_URL)
        if QDRANT_URL
        else QdrantClient(path=str(LOCAL_QDRANT_PATH))
    )
    atexit.register(client.close)  # avoids shutdown noise in local mode
    return client


def search(query: str, top_k: int = 4, min_score: float = 0.0) -> list[dict]:
    """Return the top_k most relevant guideline chunks (text, source, page, score)."""
    vector = _embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True)

    hits = _client().query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        limit=top_k,
        with_payload=True,
    ).points

    return [
        {
            "text": h.payload["text"],
            "source": h.payload["source"],
            "page": h.payload["page"],
            "score": round(h.score, 4),
        }
        for h in hits
        if h.score >= min_score
    ]


def format_context(results: list[dict]) -> str:
    """Context block for the LLM, each passage tagged with its citation."""
    return "\n\n".join(f"[{r['source']} p.{r['page']}] {r['text']}" for r in results)
