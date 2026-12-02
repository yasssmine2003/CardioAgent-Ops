import httpx
import pytest

from agents import audio_agent as audio_module
from agents import reasoning_llm_agent as llm_module
from agents.audio_agent import UNAVAILABLE, audio_agent
from agents.reasoning_llm_agent import reasoning_llm_agent


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "heart.wav"
    path.write_bytes(b"RIFF....WAVEfmt ")        # content is irrelevant: the service is mocked
    return path


def state_for(path):
    return {"audio_path": str(path), "user_question": "Is my heart recording normal?",
            "prediction": "", "probability": 0.0, "audio_error": "",
            "medical_context": "", "sources": [], "final_response": ""}


def fake_post(status=200, json=None, text=""):
    def post(url, **kwargs):
        post.url, post.kwargs = url, kwargs
        return httpx.Response(status, json=json, text=text if json is None else None,
                              request=httpx.Request("POST", url))
    return post


@pytest.mark.parametrize("french, english", [("pathologique", "pathological"), ("normal", "normal")])
def test_labels_are_translated_to_english(monkeypatch, wav, french, english):
    monkeypatch.setattr(audio_module.httpx, "post",
                        fake_post(json={"prediction": french, "probability": 0.87}))
    out = audio_agent(state_for(wav))
    assert out == {"prediction": english, "probability": 0.87, "audio_error": "",
                   "audio_result": {"prediction": french, "probability": 0.87}}


def test_recording_is_sent_as_multipart_field_file(monkeypatch, wav):
    post = fake_post(json={"prediction": "normal", "probability": 0.1})
    monkeypatch.setattr(audio_module.httpx, "post", post)
    audio_agent(state_for(wav))
    assert post.url.endswith("/predict")
    name, _, content_type = post.kwargs["files"]["file"]
    assert (name, content_type) == ("heart.wav", "audio/wav")


def test_missing_file_gives_unavailable_without_calling_the_service(monkeypatch, tmp_path):
    def must_not_run(*a, **k):
        raise AssertionError("no request expected")
    monkeypatch.setattr(audio_module.httpx, "post", must_not_run)
    out = audio_agent(state_for(tmp_path / "nope.wav"))
    assert out["prediction"] == UNAVAILABLE and "not found" in out["audio_error"]


def test_service_down_gives_unavailable(monkeypatch, wav):
    def refuse(*a, **k):
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(audio_module.httpx, "post", refuse)
    out = audio_agent(state_for(wav))
    assert out["prediction"] == UNAVAILABLE and out["probability"] == 0.0
    assert "unreachable" in out["audio_error"]


@pytest.mark.parametrize("status, detail", [(415, "Format accepté : .wav"),
                                            (422, "Audio inutilisable : trop court")])
def test_service_errors_keep_the_reason(monkeypatch, wav, status, detail):
    monkeypatch.setattr(audio_module.httpx, "post", fake_post(status, json={"detail": detail}))
    out = audio_agent(state_for(wav))
    assert out["prediction"] == UNAVAILABLE
    assert str(status) in out["audio_error"] and detail in out["audio_error"]


def test_non_json_error_body_is_handled(monkeypatch, wav):
    monkeypatch.setattr(audio_module.httpx, "post", fake_post(502, text="Bad Gateway"))
    assert "Bad Gateway" in audio_agent(state_for(wav))["audio_error"]


def test_unexpected_response_is_handled(monkeypatch, wav):
    monkeypatch.setattr(audio_module.httpx, "post",
                        fake_post(json={"prediction": "maybe", "probability": 0.5}))
    out = audio_agent(state_for(wav))
    assert out["prediction"] == UNAVAILABLE and "unexpected" in out["audio_error"]


def test_llm_prompt_says_audio_not_available(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm_module, "call_llm", lambda m: seen.setdefault("m", m) and "Answer [vhd.pdf p.12].")
    state = state_for("x.wav")
    state.update(prediction=UNAVAILABLE, medical_context="[vhd.pdf p.12] Text.", sources=["vhd.pdf p.12"])
    reasoning_llm_agent(state)
    user = seen["m"][1]["content"]
    assert user.startswith("AUDIO RESULT: not available")
    assert "0.00" not in user and "unavailable" not in user
