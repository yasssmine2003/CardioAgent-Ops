
from typing import TypedDict


class CardioState(TypedDict):
    # Input data
    audio_path: str
    user_question: str

    # AudioAgent output
    prediction: str
    probability: float

    # KnowledgeRAG-Agent output
    medical_context: str
    sources: list[str]

    # ReasoningLLM-Agent output
    final_response: str
