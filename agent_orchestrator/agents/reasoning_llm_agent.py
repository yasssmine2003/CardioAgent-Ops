import os

import httpx

from agents.guardrails import validate_answer
from agents.prompts import NO_CONTEXT_ANSWER, SYSTEM_PROMPT, USER_TEMPLATE
from graph.state import CardioState

# Docker: OLLAMA_URL=http://llm-server:11434.  Local dev: the published port.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "cardio-qwen")  # fine-tuned; baseline: qwen2.5:3b / qwen2.5:7b
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))  # first call loads the model


def call_llm(messages: list[dict]) -> str:
    """One non-streaming chat completion against the Ollama server."""
    response = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            # temperature 0: deterministic, no creative drift away from the context
            "options": {"temperature": 0, "num_ctx": 4096},
        },
        timeout=LLM_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def reasoning_llm_agent(state: CardioState) -> dict:
    print("ReasoningLLM-Agent: Generating explanation...")

    # Guardrail: without retrieved evidence we do not call the model at all.
    if not state.get("sources"):
        return {"final_response": NO_CONTEXT_ANSWER}

    user_message = USER_TEMPLATE.format(
        prediction=state["prediction"],
        probability=state["probability"],
        question=state["user_question"],
        context=state["medical_context"],
    )
    if state["prediction"] not in ("normal", "pathological"):
        # Service 3 gave no verdict: say so, instead of showing a fake "0.00" probability.
        first_line = user_message.split("\n", 1)[0]
        user_message = user_message.replace(
            first_line, "AUDIO RESULT: not available (no recording could be analysed)", 1
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    try:
        answer = call_llm(messages)
    except Exception as exc:  # server down, model not pulled, timeout...
        print(f"ReasoningLLM-Agent: LLM call failed ({exc})")
        return {
            "final_response": (
                "The language model is currently unavailable, so no explanation "
                "could be generated. This AI result is not a medical diagnosis."
            )
        }

    # Anti-hallucination guardrail (Pydantic): unsupported answers are replaced.
    result = validate_answer(
        answer, state["sources"], state["medical_context"], state["probability"]
    )
    if not result.grounded:
        print(f"ReasoningLLM-Agent: answer rejected by guardrail {result.problems}")

    return {"final_response": result.answer}
