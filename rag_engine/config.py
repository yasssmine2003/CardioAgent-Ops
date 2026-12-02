import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Data locations -------------------------------------------------------
PDF_DIR = BASE_DIR / "data" / "guidelines"      # <- put the ESC PDFs here
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PAGES_FILE = PROCESSED_DIR / "extracted_pages.json"
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"

# --- Chunking -------------------------------------------------------------
CHUNK_SIZE = 150       # words per chunk
CHUNK_OVERLAP = 30     # words shared between consecutive chunks

# --- Embeddings -----------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384      # output dimension of bge-small-en-v1.5
# bge models are trained to embed *queries* with this prefix (documents get none)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --- Qdrant ---------------------------------------------------------------
# If QDRANT_URL is set (e.g. http://vector-db:6333 inside docker-compose),
# we talk to the Qdrant container. Otherwise we use a local on-disk database.
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_PATH = BASE_DIR / "qdrant_storage"

COLLECTION_NAME = "esc_guidelines"
DEMO_COLLECTION_NAME = "cardiology_guidelines_demo"  # used by test_qdrant.py only
