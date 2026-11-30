"""Appel du Service 4 (agent-orchestrator) et lecture de son flux SSE.

Contrat du Service 4 (agent_orchestrator/app.py) :
    POST {ORCHESTRATOR_URL}/analyze   formulaire : file (.wav), question (texte)
    -> flux « text/event-stream » :
         event: stage   data: {"agent": ..., "status": "running" | "done", ...}
         event: final   data: {"answer", "sources", "prediction", "probability", "audio_error"}
         event: error   data: {"detail": ...}
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx


class OrchestratorError(Exception):
    """Le Service 4 a répondu, mais avec une erreur (code HTTP renvoyé au client)."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


async def parse_sse(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str, dict]]:
    """Transforme les lignes SSE en couples (nom de l'événement, données JSON).

    Un événement = des lignes « event: … » et « data: … », terminées par une ligne vide.
    """
    event, data = "message", []
    async for line in lines:
        if line == "":                                   # fin d'un événement
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:"):].strip())
    if data:                                             # dernier événement sans ligne vide
        yield event, json.loads("\n".join(data))


async def stream_analysis(client: httpx.AsyncClient, base_url: str, filename: str, content: bytes,
                          question: str) -> AsyncIterator[tuple[str, dict]]:
    """Envoie l'audio au Service 4 et renvoie ses événements un par un.

    Lève OrchestratorError si le Service 4 refuse la requête (format, taille...) ;
    les erreurs réseau (httpx.ConnectError, httpx.TimeoutException) remontent telles quelles.
    """
    files = {"file": (filename, content, "audio/wav")}
    async with client.stream("POST", f"{base_url}/analyze", files=files,
                             data={"question": question}) as response:
        if response.status_code != 200:
            body = await response.aread()
            try:
                detail = json.loads(body).get("detail", body.decode(errors="replace"))
            except (ValueError, AttributeError):
                detail = body.decode(errors="replace")
            raise OrchestratorError(response.status_code, f"agent-orchestrator : {detail}")
        async for event in parse_sse(response.aiter_lines()):
            yield event
