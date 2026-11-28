"""Embed chunks.json and index them in Qdrant (re-creates the collection)."""
import json
import sys
import uuid

from qdrant_client import models

from config import CHUNKS_FILE, COLLECTION_NAME, VECTOR_SIZE
from vector_store import get_client, get_embedder

BATCH_SIZE = 64


def point_id(chunk: dict) -> str:
    """Deterministic id -> re-running ingest never duplicates a chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"]))


def already_indexed() -> bool:
    client = get_client()
    try:
        return (
            client.collection_exists(COLLECTION_NAME)
            and client.count(COLLECTION_NAME).count > 0
        )
    finally:
        client.close()


def main():
    if "--skip-if-indexed" in sys.argv and already_indexed():
        print(f"Collection '{COLLECTION_NAME}' already populated - skipping ingest.")
        return

    if not CHUNKS_FILE.exists():
        print("Run extract_documents.py and chunk_documents.py first.")
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        print("chunks.json is empty - nothing to index.")
        return

    embedder = get_embedder()
    client = get_client()

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        vectors = embedder.encode(
            [c["text"] for c in batch],
            normalize_embeddings=True,
        )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(
                    # deterministic id -> re-running ingest never duplicates
                    id=point_id(c),
                    vector=vec.tolist(),
                    payload=c,
                )
                for c, vec in zip(batch, vectors)
            ],
        )
        print(f"Indexed {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    # delete_collection() does not reliably wipe local on-disk storage on
    # Windows, so explicitly drop anything not produced by this run.
    current_ids = {point_id(c) for c in chunks}
    stale, offset = [], None
    while True:
        points, offset = client.scroll(
            COLLECTION_NAME, limit=500, offset=offset, with_payload=False
        )
        stale += [p.id for p in points if str(p.id) not in current_ids]
        if offset is None:
            break
    if stale:
        client.delete(
            COLLECTION_NAME, points_selector=models.PointIdsList(points=stale)
        )
        print(f"Removed {len(stale)} stale points from a previous run")

    print(f"\nDone. Collection '{COLLECTION_NAME}' holds "
          f"{client.count(COLLECTION_NAME).count} chunks.")
    client.close()


if __name__ == "__main__":
    main()
