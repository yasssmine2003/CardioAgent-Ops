
from typing import TypedDict


class CardioState(TypedDict):
    # Input data
    audio_path: str
    user_question: str

    # AudioAgent output
    prediction: str
    probability: float
    audio_error: str  # empty when Service 3 answered
    audio_result: dict  # full Service 3 response (used by cardio-llm); {} when unavailable

    # KnowledgeRAG-Agent output
    medical_context: str
    sources: list[str]

    # ReasoningLLM-Agent output
    final_response: str
    interpretation: dict  # cardio-llm JSON (+ "source"); {} in "rag" mode or without audio
