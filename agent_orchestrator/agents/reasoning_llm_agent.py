"""ReasoningLLM-Agent: the final explanation, in one of two modes (env LLM_MODE).

    "cardio" (default with LLM_MODEL=cardio-llm): our fine-tuned model interprets the full
             Service 3 result in the format it was trained on (French JSON, validated by
             Pydantic, may not contradict Service 3); the retrieved ESC passages are quoted
             as they are, with their real tags. See agents/interpretation.py.
    "rag"    (default with any other model, e.g. qwen2.5:3b): the model writes an English
             answer from the passages, checked by the citation guardrail (guardrails.py).
"""
import os

import httpx

from agents import interpretation as interp_mod
from agents.guardrails import SENTENCE_RE, validate_answer
from agents.prompts import NO_CONTEXT_ANSWER, SYSTEM_PROMPT, USER_TEMPLATE
from graph.state import CardioState

# Docker: OLLAMA_URL=http://llm-server:11434.  Local dev: the published port.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))  # first call loads the model
LLM_MODE = os.getenv("LLM_MODE", "cardio" if LLM_MODEL.startswith("cardio-llm") else "rag")
N_QUOTED_PASSAGES = 2


def call_llm(messages: list[dict], max_tokens: int | None = None) -> str:
    """One non-streaming chat completion against the Ollama server."""
    # temperature 0: deterministic, no creative drift away from the context
    options = {"temperature": 0, "num_ctx": 4096}
    if max_tokens:
        options["num_predict"] = max_tokens
    response = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": options,
        },
        timeout=LLM_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def quoted_passages(context: str, n: int = N_QUOTED_PASSAGES) -> list[tuple[str, str]]:
    """The n best retrieved passages as (tag, first 2 sentences): quoted, never rewritten."""
    passages = []
    for block in context.split("\n\n")[:n]:
        tag, _, text = block.partition("] ")
        if not text:
            continue
        excerpt = " ".join(SENTENCE_RE.split(text.strip())[:2])
        passages.append((tag.lstrip("["), excerpt[:300].rstrip() + ("…" if len(excerpt) > 300 else "")))
    return passages


def cardio_mode(state: CardioState) -> dict:
    """cardio-llm interprets the Service 3 result; ESC passages are quoted with their tags."""
    audio_result = state.get("audio_result") or {}
    interp, source = None, ""
    if audio_result:
        try:
            raw = call_llm(interp_mod.build_messages(audio_result))
            interp, problems = interp_mod.parse_and_check(raw, audio_result)
        except Exception as exc:  # server down, model missing, timeout...
            problems = [f"LLM call failed ({exc})"]
        if problems:
            print(f"ReasoningLLM-Agent: cardio-llm answer rejected {problems} -> rule-based interpretation")
            interp, source = interp_mod.rule_based(audio_result), "règles (repli)"
        else:
            source = LLM_MODEL
    # 2nd call (only for a real question): cardio-llm answers it like its MedQuAD/MedMCQA training
    qa = None
    question = state.get("user_question", "")
    if interp_mod.needs_qa(question):
        try:
            qa = interp_mod.clean_qa(call_llm(interp_mod.build_qa_messages(question),
                                              max_tokens=interp_mod.QA_MAX_TOKENS))
        except Exception as exc:
            print(f"ReasoningLLM-Agent: question answer failed ({exc})")
        if qa is None:
            print("ReasoningLLM-Agent: no usable answer to the question (skipped)")

    passages = quoted_passages(state.get("medical_context", ""))
    answer = interp_mod.format_answer(interp, passages, state.get("audio_error", ""), qa)
    result = {**interp.model_dump(), "source": source} if interp else {}
    if qa:
        result["reponse_question"] = qa
    return {"final_response": answer,
            "sources": [tag for tag, _ in passages],          # the passages actually quoted
            "interpretation": result}


def reasoning_llm_agent(state: CardioState) -> dict:
    print("ReasoningLLM-Agent: Generating explanation...")
    if LLM_MODE == "cardio":
        return cardio_mode(state)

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
        {"role": "system", "content": SYSTEM_PROMPT.format(example_tag=state["sources"][0])},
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