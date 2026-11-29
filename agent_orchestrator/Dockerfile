# ---- Stage 1: build dependencies + pre-download the embedding model --------
FROM python:3.11-slim AS builder

WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf

# CPU-only PyTorch: the default Linux wheel bundles CUDA (~2 GB extra)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY agent_orchestrator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build context is the repo root. The embedding model name is read from
# rag_engine/config.py, the same file the indexer and rag_client.py use.
COPY rag_engine/config.py rag_engine/config.py
RUN python -c "import sys; sys.path.insert(0, 'rag_engine'); import config; \
from sentence_transformers import SentenceTransformer; \
SentenceTransformer(config.EMBEDDING_MODEL)"

# ---- Stage 2: minimal runtime image -----------------------------------------
FROM python:3.11-slim

WORKDIR /app
RUN adduser --disabled-password --gecos "" appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY rag_engine/config.py rag_engine/config.py
COPY agent_orchestrator/main.py agent_orchestrator/rag_client.py ./
COPY agent_orchestrator/agents ./agents
COPY agent_orchestrator/graph ./graph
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
