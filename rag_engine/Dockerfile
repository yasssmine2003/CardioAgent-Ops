# One-shot job: PDFs -> chunks -> embeddings -> Qdrant (vector-db service)

# ---- Stage 1: build dependencies + pre-download the embedding model --------
FROM python:3.11-slim AS builder
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf

# CPU-only PyTorch: the default Linux wheel bundles CUDA (~2 GB extra)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the model into the image so the container works offline.
# The model name comes from config.py (single source of truth).
COPY config.py .
RUN python -c "import config; from sentence_transformers import SentenceTransformer; \
SentenceTransformer(config.EMBEDDING_MODEL)"

# ---- Stage 2: minimal runtime image -----------------------------------------
FROM python:3.11-slim

WORKDIR /app
RUN adduser --disabled-password --gecos "" appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY config.py vector_store.py extract_documents.py chunk_documents.py ingest.py ./

# PDFs are mounted read-only at /app/data/guidelines; outputs stay in the container
RUN mkdir -p data/guidelines data/processed && chown -R appuser:appuser /app

USER appuser
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1

CMD ["sh", "-c", "python extract_documents.py && python chunk_documents.py && python ingest.py --skip-if-indexed"]
