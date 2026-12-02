import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import create_app


class FakeGraph:
    """Mimics graph.astream(stream_mode="updates"): one dict per finished agent."""

    def __init__(self, fail_at=None):
        self.fail_at, self.seen_state = fail_at, None

    async def astream(self, state, stream_mode):
        assert stream_mode == "updates"
        self.seen_state = dict(state)
        if self.fail_at == "audio_agent":
            raise RuntimeError("boom")
        yield {"audio_agent": {"prediction": "pathological", "probability": 0.91, "audio_error": ""}}
        yield {"knowledge_rag_agent": {"medical_context": "SECRET CONTEXT TEXT",
                                       "sources": ["vhd.pdf p.12"]}}
        yield {"reasoning_llm_agent": {"final_response": "Answer [vhd.pdf p.12]."}}


def parse_sse(text):
    events = []
    for frame in text.strip().split("\n\n"):
        lines = frame.split("\n")
        events.append((lines[0].removeprefix("event: "),
                       json.loads(lines[1].removeprefix("data: "))))
    return events


@pytest.fixture
def client():
    with TestClient(create_app(graph=FakeGraph(), warm=False)) as c:
        yield c


def post(client, name="rec.wav", content=b"RIFFdata", **data):
    return client.post("/analyze", files={"file": (name, content, "audio/wav")}, data=data)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "service": "agent-orchestrator"}


def test_stream_has_stage_events_then_final(client):
    response = post(client, question="What is a murmur?")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e for e, _ in events] == ["stage"] * 6 + ["final"]
    assert [(d["agent"], d["status"]) for e, d in events[:-1]] == [
        ("audio_agent", "running"), ("audio_agent", "done"),
        ("knowledge_rag_agent", "running"), ("knowledge_rag_agent", "done"),
        ("reasoning_llm_agent", "running"), ("reasoning_llm_agent", "done"),
    ]


def test_final_event_carries_the_result(client):
    final = parse_sse(post(client).text)[-1][1]
    assert final == {"answer": "Answer [vhd.pdf p.12].", "sources": ["vhd.pdf p.12"],
                     "prediction": "pathological", "probability": 0.91, "audio_error": "",
                     "interpretation": {}}


def test_stage_events_expose_results_but_not_the_raw_context(client):
    text = post(client).text
    done = {d["agent"]: d for e, d in parse_sse(text) if d.get("status") == "done"}
    assert done["audio_agent"]["prediction"] == "pathological"
    assert done["knowledge_rag_agent"]["sources"] == ["vhd.pdf p.12"]
    assert "SECRET CONTEXT TEXT" not in text


def test_question_is_passed_to_the_graph_and_defaults_when_blank():
    graph = FakeGraph()
    with TestClient(create_app(graph=graph, warm=False)) as c:
        post(c, question="  Is it serious?  ")
        assert graph.seen_state["user_question"] == "Is it serious?"
        post(c, question="   ")
        assert graph.seen_state["user_question"] == app_module.DEFAULT_QUESTION
        post(c)
        assert graph.seen_state["user_question"] == app_module.DEFAULT_QUESTION


@pytest.mark.parametrize("name, content, status", [
    ("rec.mp3", b"data", 415),
    ("rec.wav", b"", 400),
])
def test_bad_uploads_are_rejected_before_streaming(client, name, content, status):
    assert post(client, name=name, content=content).status_code == status


def test_too_large_upload_is_rejected(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_MB", 0.00001)
    with TestClient(create_app(graph=FakeGraph(), warm=False)) as c:
        assert post(c, content=b"x" * 100).status_code == 413


def test_overlong_question_is_rejected(client):
    assert post(client, question="x" * 501).status_code == 422


def test_missing_file_is_rejected(client):
    assert client.post("/analyze", data={"question": "hi"}).status_code == 422


def test_pipeline_crash_becomes_an_error_event():
    with TestClient(create_app(graph=FakeGraph(fail_at="audio_agent"), warm=False)) as c:
        events = parse_sse(post(c).text)
    assert events[-1][0] == "error" and "boom" in events[-1][1]["detail"]
    assert "final" not in [e for e, _ in events]


def test_real_graph_end_to_end_with_mocked_services(monkeypatch):
    """The real LangGraph wiring, with the three network/model calls replaced."""
    from agents import audio_agent as audio_mod, knowledge_rag_agent as rag_mod
    from agents import reasoning_llm_agent as llm_mod
    import rag_client

    monkeypatch.setattr(audio_mod.httpx, "post", lambda *a, **k: __import__("httpx").Response(
        200, json={"prediction": "pathologique", "probability": 0.8},
        request=__import__("httpx").Request("POST", "http://x")))
    monkeypatch.setattr(rag_client, "search", lambda q, top_k=4, **kw: [
        {"text": "Echocardiography is recommended.", "source": "vhd.pdf", "page": 12, "score": 0.9}])
    monkeypatch.setattr(llm_mod, "call_llm", lambda m: "Echo is recommended [vhd.pdf p.12].")

    with TestClient(create_app(warm=False)) as c:
        events = parse_sse(post(c, question="When is echocardiography recommended?").text)
    final = events[-1]
    assert final[0] == "final"
    assert final[1]["prediction"] == "pathological" and final[1]["sources"] == ["vhd.pdf p.12"]
    assert final[1]["answer"].endswith("Please consult a cardiologist.")
