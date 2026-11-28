import pytest

import rag_client
from agents import reasoning_llm_agent as llm_module
from agents.knowledge_rag_agent import NO_CONTEXT, knowledge_rag_agent
from agents.prompts import NO_CONTEXT_ANSWER
from agents.reasoning_llm_agent import reasoning_llm_agent


def make_state(prediction="pathological", question="Is my heart recording normal?"):
    return {
        "audio_path": "patient.wav",
        "user_question": question,
        "prediction": prediction,
        "probability": 0.9,
        "medical_context": "",
        "sources": [],
        "final_response": "",
    }


FAKE_HITS = [
    {"text": "Aortic stenosis is ...", "source": "vhd.pdf", "page": 12, "score": 0.8},
    {"text": "Mitral regurgitation is ...", "source": "vhd.pdf", "page": 37, "score": 0.7},
]


def test_returns_context_and_sources(monkeypatch):
    monkeypatch.setattr(rag_client, "search", lambda q, top_k=4, **kw: FAKE_HITS)

    out = knowledge_rag_agent(make_state())

    assert "[vhd.pdf p.12] Aortic stenosis is ..." in out["medical_context"]
    assert out["sources"] == ["vhd.pdf p.12", "vhd.pdf p.37"]


@pytest.mark.parametrize("prediction, expected", [
    ("pathological", "murmur"),
    ("normal", "normal heart sounds"),
])
def test_hint_query_is_added_alongside_question_only_query(monkeypatch, prediction, expected):
    queries = []

    def fake_search(query, top_k=4, **kw):
        queries.append(query)
        return FAKE_HITS

    monkeypatch.setattr(rag_client, "search", fake_search)
    knowledge_rag_agent(make_state(prediction=prediction))

    # 1) the question on its own (so specific questions are not diluted)
    assert queries[0] == "Is my heart recording normal?"
    # 2) the question anchored on the audio prediction
    assert expected in queries[1] and "Is my heart recording normal?" in queries[1]


def test_results_of_both_queries_are_fused(monkeypatch):
    only_question = [{"text": "specific answer", "source": "a.pdf", "page": 1, "score": 0.9}]
    with_hint = [{"text": "generic valve text", "source": "b.pdf", "page": 2, "score": 0.8}]

    def fake_search(query, top_k=4, **kw):
        return with_hint if "murmur" in query else only_question

    monkeypatch.setattr(rag_client, "search", fake_search)
    out = knowledge_rag_agent(make_state())

    assert set(out["sources"]) == {"a.pdf p.1", "b.pdf p.2"}


def test_off_topic_question_is_gated(monkeypatch):
    low = [{"text": "unrelated", "source": "a.pdf", "page": 1, "score": 0.45}]
    monkeypatch.setattr(rag_client, "search", lambda q, top_k=4, **kw: low)

    out = knowledge_rag_agent(make_state(question="What is the capital of France?"))

    assert out["medical_context"] == NO_CONTEXT
    assert out["sources"] == []


def test_empty_question_uses_hint_only(monkeypatch):
    queries = []

    def fake_search(query, top_k=4, **kw):
        queries.append(query)
        return FAKE_HITS

    monkeypatch.setattr(rag_client, "search", fake_search)
    out = knowledge_rag_agent(make_state(question=""))

    assert len(queries) == 1 and "murmur" in queries[0]
    assert out["sources"]

def test_vector_db_failure_does_not_crash(monkeypatch):
    def boom(*a, **kw):
        raise ConnectionError("vector-db unreachable")

    monkeypatch.setattr(rag_client, "search", boom)

    out = knowledge_rag_agent(make_state())

    assert out["medical_context"] == NO_CONTEXT
    assert out["sources"] == []


def test_empty_result_falls_back_to_no_context(monkeypatch):
    monkeypatch.setattr(rag_client, "search", lambda *a, **kw: [])

    assert knowledge_rag_agent(make_state())["medical_context"] == NO_CONTEXT


# ---------------------------------------------------------------------------
# ReasoningLLM-Agent
# ---------------------------------------------------------------------------
def state_with_context(sources=("vhd.pdf p.12",)):
    s = make_state()
    s["medical_context"] = "[vhd.pdf p.12] Aortic stenosis is ..."
    s["sources"] = list(sources)
    return s


def test_llm_receives_context_and_rules(monkeypatch):
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "Answer [vhd.pdf p.12]."

    monkeypatch.setattr(llm_module, "call_llm", fake_llm)

    out = reasoning_llm_agent(state_with_context())

    assert out["final_response"].startswith("Answer [vhd.pdf p.12].")
    assert out["final_response"].endswith("Please consult a cardiologist.")
    system, user = seen["messages"]
    assert system["role"] == "system" and "ONLY" in system["content"]
    assert "[vhd.pdf p.12] Aortic stenosis is ..." in user["content"]
    assert "Is my heart recording normal?" in user["content"]
    assert "pathological" in user["content"]


def test_llm_not_called_without_sources(monkeypatch):
    def must_not_run(messages):
        raise AssertionError("LLM must not be called without retrieved evidence")

    monkeypatch.setattr(llm_module, "call_llm", must_not_run)

    out = reasoning_llm_agent(state_with_context(sources=()))

    assert out["final_response"] == NO_CONTEXT_ANSWER


def test_llm_server_down_returns_safe_message(monkeypatch):
    def boom(messages):
        raise ConnectionError("llm-server unreachable")

    monkeypatch.setattr(llm_module, "call_llm", boom)

    out = reasoning_llm_agent(state_with_context())

    assert "unavailable" in out["final_response"]
    assert "not a medical diagnosis" in out["final_response"]



def test_unsupported_llm_answer_is_replaced_by_guardrail(monkeypatch):
    # cites a page that was never retrieved -> must be rejected
    monkeypatch.setattr(llm_module, "call_llm", lambda m: "Do X [vhd.pdf p.99].")

    out = reasoning_llm_agent(state_with_context())

    assert "could not produce an answer that is fully supported" in out["final_response"]
    assert "[vhd.pdf p.99]" not in out["final_response"]
