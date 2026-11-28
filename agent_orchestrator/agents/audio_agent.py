
from graph.state import CardioState


def audio_agent(state: CardioState) -> dict:
    print("AudioAgent: Processing audio...")

    # Mock response from Service 3
    return {
        "prediction": "pathological",
        "probability": 0.91
    }
