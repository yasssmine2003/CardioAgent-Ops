"""HTTP API of Service 4 (agent-orchestrator), called by the api-gateway.

    GET  /health    -> {"status": "ok", "service": "agent-orchestrator"}
    POST /analyze   multipart: file (.wav), question (text, optional)
                    -> Server-Sent Events (text/event-stream):

        event: stage    data: {"agent": "audio_agent", "status": "running"}
        event: stage    data: {"agent": "audio_agent", "status": "done",
                               "prediction": "pathological", "probability": 0.91}
        ... same for knowledge_rag_agent (adds "sources") and reasoning_llm_agent ...
        event: final    data: {"answer": "...", "sources": [...], "prediction": "...",
                               "probability": 0.91, "audio_error": "",
                               "interpretation": {...}}   (cardio-llm JSON, {} in "rag" mode)
        event: error    data: {"detail": "..."}        (only if the pipeline crashes)

The final answer is sent in one piece, not token by token: the guardrail must validate
the whole answer before the user may see any of it.

Run locally (from agent_orchestrator/):  uvicorn app:app --port 8001
Docs: http://localhost:8001/docs
"""
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from graph.workflow import build_graph

logger = logging.getLogger("agent_orchestrator.api")

MAX_UPLOAD_MB = float(os.getenv("ORCHESTRATOR_MAX_UPLOAD_MB", "20"))
MAX_QUESTION_CHARS = 500
DEFAULT_QUESTION = "Is my heart recording normal?"
PIPELINE = ["audio_agent", "knowledge_rag_agent", "reasoning_llm_agent"]  # graph order


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stage_summary(agent: str, update: dict) -> dict:
    """What the client may show when an agent finishes (no raw context text)."""
    summary = {"agent": agent, "status": "done"}
    if agent == "audio_agent":
        summary.update(prediction=update.get("prediction"),
                       probability=update.get("probability"),
                       audio_error=update.get("audio_error", ""))
    elif agent == "knowledge_rag_agent":
        summary.update(sources=update.get("sources", []))
    return summary


def warm_up() -> None:
    """Load the embedding model once at start-up so the first request is not slower."""
    import rag_client

    rag_client._embedder()


def create_app(graph=None, warm: bool | None = None) -> FastAPI:
    """App factory: tests pass a fake graph and warm=False."""
    do_warm = (os.getenv("WARM_UP", "1") == "1") if warm is None else warm

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.graph = graph or build_graph()
        if do_warm:
            try:
                await run_in_threadpool(warm_up)
                logger.info("Embedding model loaded")
            except Exception as exc:  # the service still starts; search() will report it
                logger.warning("Warm-up failed: %s", exc)
        yield

    app = FastAPI(title="CardioAgent-Ops - agent-orchestrator", version="1.0.0",
                  lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "agent-orchestrator"}

    @app.post("/analyze")
    async def analyze(
        file: UploadFile = File(..., description="Heart recording (.wav)"),
        question: str = Form(DEFAULT_QUESTION),
    ) -> StreamingResponse:
        # Input checks happen BEFORE the stream starts, so errors are normal HTTP errors.
        if Path(file.filename or "").suffix.lower() != ".wav":
            raise HTTPException(status_code=415, detail="Accepted format: .wav")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")
        if len(content) > MAX_UPLOAD_MB * 1e6:
            raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB:g} MB")
        question = question.strip() or DEFAULT_QUESTION
        if len(question) > MAX_QUESTION_CHARS:
            raise HTTPException(status_code=422,
                                detail=f"Question longer than {MAX_QUESTION_CHARS} characters")

        async def events() -> AsyncIterator[str]:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "audio.wav"
                path.write_bytes(content)
                state = {
                    "audio_path": str(path), "user_question": question,
                    "prediction": "", "probability": 0.0, "audio_error": "", "audio_result": {},
                    "medical_context": "", "sources": [], "final_response": "", "interpretation": {},
                }
                try:
                    yield sse("stage", {"agent": PIPELINE[0], "status": "running"})
                    async for chunk in app.state.graph.astream(state, stream_mode="updates"):
                        for agent, update in chunk.items():
                            state.update(update)
                            yield sse("stage", stage_summary(agent, update))
                            nxt = PIPELINE.index(agent) + 1
                            if nxt < len(PIPELINE):
                                yield sse("stage", {"agent": PIPELINE[nxt], "status": "running"})
                    yield sse("final", {
                        "answer": state["final_response"],
                        "sources": state["sources"],
                        "prediction": state["prediction"],
                        "probability": state["probability"],
                        "audio_error": state["audio_error"],
                        "interpretation": state.get("interpretation", {}),
                    })
                except Exception as exc:
                    logger.exception("Pipeline failed")
                    yield sse("error", {"detail": f"Pipeline failed: {exc}"})

        return StreamingResponse(
            events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
