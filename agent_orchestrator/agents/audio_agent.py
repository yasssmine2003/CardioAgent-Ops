"""AudioAgent: sends the recording to Service 3 (audio-engine) and returns its verdict.

Service 3 contract (see audio_engine/src/api.py):
    POST {AUDIO_ENGINE_URL}/predict   multipart field "file" (.wav)
    -> {"prediction": "normal" | "pathologique", "probability": 0..1, ...}

Labels are translated to English ("pathological") because the prompts, the retrieval
hints and the fine-tuning dataset all use that word.
"""
import os
from pathlib import Path

import httpx

from graph.state import CardioState

# Docker: AUDIO_ENGINE_URL=http://audio-engine:8000.  Local dev: the published port.
AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://localhost:8000")
AUDIO_TIMEOUT = float(os.getenv("AUDIO_TIMEOUT", "60"))

LABELS = {"normal": "normal", "pathologique": "pathological"}
UNAVAILABLE = "unavailable"


def _unavailable(reason: str) -> dict:
    """The pipeline keeps going without an audio verdict instead of crashing."""
    print(f"AudioAgent: no audio result ({reason})")
    return {"prediction": UNAVAILABLE, "probability": 0.0, "audio_error": reason, "audio_result": {}}


def audio_agent(state: CardioState) -> dict:
    print("AudioAgent: Processing audio...")

    path = Path(state["audio_path"])
    if not path.is_file():
        return _unavailable(f"audio file not found: {path}")

    try:
        with path.open("rb") as audio:
            response = httpx.post(
                f"{AUDIO_ENGINE_URL}/predict",
                files={"file": (path.name, audio, "audio/wav")},
                timeout=AUDIO_TIMEOUT,
            )
    except httpx.HTTPError as exc:  # service down, timeout...
        return _unavailable(f"audio-engine unreachable ({exc})")

    if response.status_code != 200:
        # 415 wrong format, 422 too short/silent, 503 model not loaded...
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return _unavailable(f"audio-engine returned {response.status_code}: {detail}")

    try:
        body = response.json()
        prediction = LABELS[body["prediction"]]
        probability = float(body["probability"])
    except (ValueError, KeyError, TypeError) as exc:
        return _unavailable(f"unexpected audio-engine response ({exc!r})")

    # the full response is kept for cardio-llm, which was trained on this exact format
    return {"prediction": prediction, "probability": probability, "audio_error": "",
            "audio_result": body}
