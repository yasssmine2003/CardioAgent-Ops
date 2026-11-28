# ---- Stage 1: build dependencies + pre-download the embedding model --------
FROM python:3.11-slim AS builder

WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf

# CPU-only PyTorch: the default Linux wheel bundles CUDA (~2 GB extra)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-en-v1.5')"

# ---- Stage 2: minimal runtime image -----------------------------------------
FROM python:3.11-slim

WORKDIR /app
RUN adduser --disabled-password --gecos "" appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY main.py rag_client.py ./
COPY agents ./agents
COPY graph ./graph
RUN chown -R appuser:appuser /app

USER appuser
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1

# Placeholder: runs the 3-agent graph once. Replace with
#   uvicorn <app>:app --host 0.0.0.0 --port 8001
# when the orchestrator gets its SSE endpoint.
CMD ["python", "main.py"]
