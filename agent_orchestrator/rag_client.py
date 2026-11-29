"""Read-only client for the guideline index built by rag_engine/ingest.py.

Single source of truth: the collection name, embedding model, query prefix and local
index path are read from rag_engine/config.py, the same file the indexer uses, so the
two sides cannot drift apart.  Docker: the orchestrator image copies that one file to
/app/rag_engine/config.py.  Local dev: it is read from the sibling rag_engine/ folder.
"""
import atexit
import importlib.util
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

_HERE = Path(__file__).resolve().parent


def _load_rag_config():
    # Loaded by path under its own name: "import config" would clash with other modules.
    for folder in (_HERE / "rag_engine", _HERE.parent / "rag_engine"):
        path = folder / "config.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("rag_config", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("rag_engine/config.py not found next to the orchestrator")


_cfg = _load_rag_config()
COLLECTION_NAME = _cfg.COLLECTION_NAME
EMBEDDING_MODEL = _cfg.EMBEDDING_MODEL
QUERY_PREFIX = _cfg.QUERY_PREFIX
QDRANT_URL = _cfg.QDRANT_URL            # Docker: http://vector-db:6333 ; local dev: None
LOCAL_QDRANT_PATH = _cfg.QDRANT_PATH    # local dev: rag_engine/qdrant_storage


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
