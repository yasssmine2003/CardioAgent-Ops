"""Tests d'intégration de l'api-gateway (HTTPX), avec un FAUX Service 4."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import config
from main import create_app

FINAL = {"answer": "Normal heart sounds [esc.pdf p.3]. This AI result is not a medical diagnosis.",
         "sources": ["esc.pdf p.3"], "prediction": "normal", "probability": 0.12, "audio_error": ""}


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_ok():
    return (sse("stage", {"agent": "audio_agent", "status": "running"})
            + sse("stage", {"agent": "audio_agent", "status": "done", "prediction": "normal", "probability": 0.12})
            + sse("stage", {"agent": "knowledge_rag_agent", "status": "done", "sources": ["esc.pdf p.3"]})
            + sse("stage", {"agent": "reasoning_llm_agent", "status": "done"})
            + sse("final", FINAL))


def make_client(handler, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    return TestClient(create_app(transport=httpx.MockTransport(handler)))


WAV = ("coeur.wav", b"RIFF....WAVEfake", "audio/wav")


def test_health(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(200), tmp_path, monkeypatch) as c:
        assert c.get("/health").json()["status"] == "UP"


def test_analyze_ok_and_upload_saved(tmp_path, monkeypatch):
    seen = {}
    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = request.content
        return httpx.Response(200, text=stream_ok(), headers={"content-type": "text/event-stream"})
    with make_client(handler, tmp_path, monkeypatch) as c:
        r = c.post("/analyze_pcg", files={"file": WAV}, data={"question": "Is it normal?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] == "normal" and body["sources"] == ["esc.pdf p.3"]
    assert [s["agent"] for s in body["stages"]] == ["audio_agent", "knowledge_rag_agent", "reasoning_llm_agent"]
    assert seen["url"].endswith("/analyze") and b"Is it normal?" in seen["body"]
    assert (tmp_path / "uploads" / f"{body['analysis_id']}.wav").read_bytes() == WAV[1]


@pytest.mark.parametrize("files, code", [
    ({"file": ("coeur.mp3", b"x", "audio/mpeg")}, 415),
    ({"file": ("coeur.wav", b"", "audio/wav")}, 400),
])
def test_bad_input_never_reaches_service4(files, code, tmp_path, monkeypatch):
    def handler(request):
        raise AssertionError("le Service 4 ne doit pas être appelé")
    with make_client(handler, tmp_path, monkeypatch) as c:
        assert c.post("/analyze_pcg", files=files).status_code == code


def test_service4_down_gives_503(tmp_path, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")
    with make_client(handler, tmp_path, monkeypatch) as c:
        assert c.post("/analyze_pcg", files={"file": WAV}).status_code == 503


def test_service4_timeout_gives_504(tmp_path, monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("slow")
    with make_client(handler, tmp_path, monkeypatch) as c:
        assert c.post("/analyze_pcg", files={"file": WAV}).status_code == 504


def test_service4_error_event_gives_502(tmp_path, monkeypatch):
    body = sse("stage", {"agent": "audio_agent", "status": "running"}) + sse("error", {"detail": "boom"})
    with make_client(lambda r: httpx.Response(200, text=body), tmp_path, monkeypatch) as c:
        r = c.post("/analyze_pcg", files={"file": WAV})
    assert r.status_code == 502 and "boom" in r.json()["detail"]


def test_service4_refusal_is_passed_on(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(415, json={"detail": "Accepted format: .wav"}), tmp_path, monkeypatch) as c:
        r = c.post("/analyze_pcg", files={"file": WAV})
    assert r.status_code == 415


def test_invalid_final_gives_502(tmp_path, monkeypatch):
    bad = sse("final", {**FINAL, "prediction": "malade"})
    with make_client(lambda r: httpx.Response(200, text=bad), tmp_path, monkeypatch) as c:
        assert c.post("/analyze_pcg", files={"file": WAV}).status_code == 502


# ============================ Flux en direct (/analyze_pcg/stream) ============================

def read_events(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = lines[0].removeprefix("event: ")
        events.append((name, json.loads(lines[1].removeprefix("data: "))))
    return events


def test_stream_relays_agents_then_final(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(200, text=stream_ok()), tmp_path, monkeypatch) as c:
        r = c.post("/analyze_pcg/stream", files={"file": WAV})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = read_events(r.text)
    names = [e for e, _ in events]
    assert names[0] == "accepted" and names[-1] == "final" and names.count("stage") == 4
    accepted, final = events[0][1], events[-1][1]
    assert final["analysis_id"] == accepted["analysis_id"] and final["prediction"] == "normal"


def test_stream_bad_input_is_a_normal_http_error(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(200), tmp_path, monkeypatch) as c:
        assert c.post("/analyze_pcg/stream", files={"file": ("a.mp3", b"x", "audio/mpeg")}).status_code == 415


def test_stream_service4_down_gives_error_event(tmp_path, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")
    with make_client(handler, tmp_path, monkeypatch) as c:
        events = read_events(c.post("/analyze_pcg/stream", files={"file": WAV}).text)
    assert events[-1][0] == "error" and events[-1][1]["status_code"] == 503


def test_web_page_is_served(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(200), tmp_path, monkeypatch) as c:
        r = c.get("/")
    assert r.status_code == 200 and "/analyze_pcg/stream" in r.text


# ============================ Santé de la plateforme (/health/platform) ============================

def test_platform_all_up(tmp_path, monkeypatch):
    with make_client(lambda r: httpx.Response(200, json={}), tmp_path, monkeypatch) as c:
        body = c.get("/health/platform").json()
    assert body["status"] == "UP"
    assert set(body["dependencies"]) == {"agent-orchestrator", "audio-engine", "vector-db", "llm-server"}


def test_platform_degraded_when_a_service_is_down(tmp_path, monkeypatch):
    def handler(request):
        if request.url.host == "agent-orchestrator":
            raise httpx.ConnectError("refused")
        if request.url.host == "llm-server":
            return httpx.Response(500)
        return httpx.Response(200, json={})
    with make_client(handler, tmp_path, monkeypatch) as c:
        r = c.get("/health/platform")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "DEGRADED"
    assert body["dependencies"]["agent-orchestrator"] == {"status": "down", "detail": "ConnectError"}
    assert body["dependencies"]["llm-server"]["detail"] == "HTTP 500"
    assert body["dependencies"]["audio-engine"]["status"] == "up"


def test_cardio_llm_interpretation_is_passed_through(tmp_path, monkeypatch):
    interp = {"resultat": "normal", "fiabilite": "élevée", "cas_limite": False, "source": "cardio-llm"}
    stream = stream_ok().replace(sse("final", FINAL), sse("final", {**FINAL, "interpretation": interp}))
    handler = lambda r: httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})
    with make_client(handler, tmp_path, monkeypatch) as c:
        body = c.post("/analyze_pcg", files={"file": WAV}).json()
    assert body["interpretation"] == interp
