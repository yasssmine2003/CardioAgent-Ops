"""Query the guideline index. Used by the KnowledgeRAG-Agent."""
import sys

from config import COLLECTION_NAME, QUERY_PREFIX
from vector_store import get_client, get_embedder


def search(query: str, top_k: int = 4, min_score: float = 0.0) -> list[dict]:
    """Return the top_k most relevant guideline chunks with their source/page."""
    vector = get_embedder().encode(
        QUERY_PREFIX + query, normalize_embeddings=True
    ).tolist()

    client = get_client()
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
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
    """Build the context string handed to the LLM, with citations."""
    return "\n\n".join(
        f"[{r['source']} p.{r['page']}] {r['text']}" for r in results
    )


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What are the causes of a heart murmur?"
    for r in search(question):
        print(f"{r['score']}  {r['source']} p.{r['page']}\n  {r['text'][:200]}...\n")
