"""Configuration de l'api-gateway (Service 5) : tout se règle par variables d'environnement.

Dans Docker Compose, les autres services sont joints par leur nom sur le réseau interne.
"""
import os
from pathlib import Path

# Service 4 (agent-orchestrator) : il appelle lui-même audio-engine, vector-db et llm-server
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8001")

# Le LLM tourne sur processeur : une analyse complète peut prendre plusieurs minutes
ORCHESTRATOR_TIMEOUT_S = float(os.getenv("ORCHESTRATOR_TIMEOUT_S", "600"))

# Copie de chaque enregistrement reçu (volume Docker « wav_dataset »)
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/app/uploads"))

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_QUESTION_CHARS = 500                     # même limite que le Service 4
DEFAULT_QUESTION = "Is my heart recording normal?"
ALLOWED_SUFFIX = ".wav"

# Services surveillés par /health/platform : nom -> adresse de leur contrôle de santé
DEPENDENCIES = {
    "agent-orchestrator": f"{ORCHESTRATOR_URL}/health",                                        # Service 4
    "audio-engine": f"{os.getenv('AUDIO_ENGINE_URL', 'http://audio-engine:8000')}/health",     # Service 3
    "vector-db": f"{os.getenv('VECTOR_DB_URL', 'http://vector-db:6333')}/healthz",             # Service 2
    "llm-server": f"{os.getenv('LLM_SERVER_URL', 'http://llm-server:11434')}/api/tags",        # Service 1
}
HEALTH_TIMEOUT_S = 3.0
