
from typing import TypedDict


class CardioState(TypedDict):
    # Input data
    audio_path: str
    user_question: str

    # AudioAgent output
    prediction: str
    probability: float
    audio_error: str  # empty when Service 3 answered

    # KnowledgeRAG-Agent output
    medical_context: str
    sources: list[str]

    # ReasoningLLM-Agent output
    final_response: str
