"""Service 5 — api-gateway : point d'entrée unique de la plateforme CardioAgent-Ops.

    GET  /                     page web (envoi du .wav, suivi des agents, résultat)
    GET  /health               santé de la gateway seule (utilisée par Docker)
    GET  /health/platform      état des 4 autres services (supervision)
    POST /analyze_pcg          .wav (+ question) -> réponse JSON complète, validée par Pydantic [A]
    POST /analyze_pcg/stream   même analyse, avec la progression des agents en direct (SSE)

Chemin d'une analyse :
    client -> api-gateway -> agent-orchestrator (Service 4)
                               ├─ audio-engine (Service 3)
                               ├─ vector-db    (Service 2)
                               └─ llm-server   (Service 1)

Lancement local (depuis api-gateway/) :
    ORCHESTRATOR_URL=http://localhost:8001 UPLOAD_DIR=./uploads uvicorn main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

import config
from orchestrator_client import OrchestratorError, stream_analysis
from question_guard import check_question
from schemas import AnalysisResult, Stage

logger = logging.getLogger("api_gateway")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class GatewayError(Exception):
    """Échec d'une analyse : code HTTP + message pour le client."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """Fabrique l'application. Les tests passent un faux transport (faux Service 4)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Un seul client HTTP pour toute la vie du service (connexions réutilisées)
        app.state.http = httpx.AsyncClient(transport=transport,
                                           timeout=httpx.Timeout(config.ORCHESTRATOR_TIMEOUT_S, connect=5))
        yield
        await app.state.http.aclose()

    app = FastAPI(title="CardioAgent-Ops — api-gateway", version="2.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=FileResponse)
    async def read_root():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health_check():
        """La gateway elle-même répond : utilisé par le HEALTHCHECK Docker."""
        return {"status": "UP", "service": "api-gateway"}

    @app.get("/health/platform")
    async def platform_health():
        """Interroge les 4 autres services en parallèle (3 s maximum chacun).

        UP = tout répond ; DEGRADED = au moins un service ne répond pas.
        Toujours un code 200 : c'est un rapport, pas une panne de la gateway.
        """
        names = list(config.DEPENDENCIES)
        checks = await asyncio.gather(*(check_service(app.state.http, config.DEPENDENCIES[n]) for n in names))
        services = dict(zip(names, checks))
        status = "UP" if all(c["status"] == "up" for c in checks) else "DEGRADED"
        return {"status": status, "service": "api-gateway", "dependencies": services}

    @app.post("/analyze_pcg", response_model=AnalysisResult)
    async def analyze_pcg(
        file: UploadFile = File(..., description="Enregistrement cardiaque (.wav)"),
        question: str = Form(config.DEFAULT_QUESTION, description="Question du patient (facultative)"),
    ) -> AnalysisResult:
        """Attend la fin des agents et renvoie un seul JSON."""
        request = await prepare(file, question)
        try:
            async for event, data in run_analysis(app.state.http, request):
                if event == "final":
                    return data
        except GatewayError as exc:
            raise HTTPException(exc.status_code, exc.detail) from exc
        raise HTTPException(502, "Réponse incomplète de agent-orchestrator")   # n'arrive pas en pratique

    @app.post("/analyze_pcg/stream")
    async def analyze_pcg_stream(
        file: UploadFile = File(..., description="Enregistrement cardiaque (.wav)"),
        question: str = Form(config.DEFAULT_QUESTION, description="Question du patient (facultative)"),
    ) -> StreamingResponse:
        """Relaie la progression des agents en direct (pour la page web).

        Événements : accepted -> stage (plusieurs) -> final | error {"status_code", "detail"}
        """
        request = await prepare(file, question)       # erreurs d'entrée = erreurs HTTP normales

        async def events() -> AsyncIterator[str]:
            yield sse("accepted", {"analysis_id": request["analysis_id"], "filename": request["filename"]})
            try:
                async for event, data in run_analysis(app.state.http, request):
                    yield sse(event, data.model_dump() if event == "final" else data)
            except GatewayError as exc:                # le flux a déjà commencé : erreur dans le flux
                yield sse("error", {"status_code": exc.status_code, "detail": exc.detail})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


# ============================ Étapes d'une analyse ============================

async def prepare(file: UploadFile, question: str) -> dict:
    """1. Vérifier l'entrée  2. garder une copie de l'enregistrement."""
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() != config.ALLOWED_SUFFIX:
        raise HTTPException(415, "Format accepté : .wav")
    content = await file.read()
    if not content:
        raise HTTPException(400, "Fichier vide")
    if len(content) > config.MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"Fichier de plus de {config.MAX_UPLOAD_MB:g} Mo")
    question = question.strip() or config.DEFAULT_QUESTION
    if len(question) > config.MAX_QUESTION_CHARS:
        raise HTTPException(422, f"Question de plus de {config.MAX_QUESTION_CHARS} caractères")
    guard = check_question(question)                  # garde-fou d'entrée (question_guard.py)
    if not guard.allowed:
        logger.warning("Question refusée (catégorie : %s)", guard.category)   # pas le texte : vie privée
        raise HTTPException(422, guard.message)

    analysis_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    save_upload(analysis_id, content)
    return {"analysis_id": analysis_id, "filename": filename, "content": content,
            "question": question, "start": time.perf_counter()}


def save_upload(analysis_id: str, content: bytes) -> None:
    """Copie dans le volume wav_dataset (traçabilité) ; un échec n'empêche pas l'analyse."""
    try:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (config.UPLOAD_DIR / f"{analysis_id}.wav").write_bytes(content)
    except OSError as exc:
        logger.warning("Copie de l'enregistrement impossible : %s", exc)


async def run_analysis(client: httpx.AsyncClient, request: dict) -> AsyncIterator[tuple[str, object]]:
    """3. Transmettre au Service 4 et relayer ses événements  4. valider la réponse finale.

    Renvoie ("stage", dict) pour chaque étape d'un agent, puis ("final", AnalysisResult).
    Lève GatewayError en cas d'échec.
    """
    stages, final = [], None
    try:
        async for event, data in stream_analysis(client, config.ORCHESTRATOR_URL, request["filename"],
                                                 request["content"], request["question"]):
            if event == "stage":
                if data.get("status") == "done":
                    stages.append(Stage(agent=data.get("agent", "?"), status="done"))
                yield "stage", data
            elif event == "error":
                raise GatewayError(502, f"Erreur dans les agents : {data.get('detail', '')}")
            elif event == "final":
                final = data
    except OrchestratorError as exc:              # le Service 4 a refusé la requête
        code = exc.status_code if exc.status_code in (400, 413, 415, 422) else 502
        raise GatewayError(code, exc.detail) from exc
    except httpx.TimeoutException as exc:
        raise GatewayError(504, f"agent-orchestrator trop lent (> {config.ORCHESTRATOR_TIMEOUT_S:g} s)") from exc
    except httpx.HTTPError as exc:                # connexion impossible, coupure...
        raise GatewayError(503, f"agent-orchestrator injoignable ({type(exc).__name__})") from exc

    if final is None:
        raise GatewayError(502, "Réponse incomplète de agent-orchestrator (pas d'événement final)")
    try:
        result = AnalysisResult(analysis_id=request["analysis_id"], filename=request["filename"],
                                question=request["question"], stages=stages,
                                duration_s=round(time.perf_counter() - request["start"], 2), **final)
    except ValidationError as exc:
        logger.error("Réponse invalide du Service 4 : %s", exc)
        raise GatewayError(502, "Réponse de agent-orchestrator non conforme au schéma") from exc
    yield "final", result


async def check_service(client: httpx.AsyncClient, url: str) -> dict:
    """Un service est « up » s'il répond 200 à son contrôle de santé."""
    start = time.perf_counter()
    try:
        response = await client.get(url, timeout=config.HEALTH_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return {"status": "down", "detail": type(exc).__name__}
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    if response.status_code != 200:
        return {"status": "down", "detail": f"HTTP {response.status_code}", "latency_ms": latency_ms}
    return {"status": "up", "latency_ms": latency_ms}


def sse(event: str, data: dict) -> str:
    """Un événement Server-Sent Events."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


app = create_app()