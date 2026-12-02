import os

import rag_client
from graph.state import CardioState

TOP_K = 4

# Question-only similarity below this means the question is not about cardiology
# at all (measured: off-topic <= 0.50, any heart question >= 0.67).
MIN_QUESTION_SCORE = float(os.getenv("MIN_QUESTION_SCORE", "0.60"))

# A hint derived from the audio result. It helps vague questions ("Is my heart
# recording normal?") but dilutes specific ones, so it is only used as a SECOND
# query and its results are fused with those of the question alone.
QUERY_HINTS = {
    "pathological": "abnormal heart sound murmur valvular heart disease "
                    "diagnosis echocardiography management",
    "normal": "normal heart sounds innocent murmur when further "
              "cardiac evaluation is needed",
}

NO_CONTEXT = (
    "No guideline passage could be retrieved. Do not make clinical claims "
    "that are not supported by the retrieved guidelines."
)

RRF_K = 60  # reciprocal-rank-fusion constant


def _fuse(result_lists: list[list[dict]], top_k: int) -> list[dict]:
    """Reciprocal rank fusion: a chunk ranked high in either list stays high."""
    scores, items = {}, {}
    for results in result_lists:
        for rank, r in enumerate(results, start=1):
            key = (r["source"], r["page"], r["text"][:80])
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            items.setdefault(key, r)
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [items[k] for k in best]


def knowledge_rag_agent(state: CardioState) -> dict:
    print("KnowledgeRAG-Agent: Retrieving knowledge...")

    question = (state.get("user_question") or "").strip()
    hint = QUERY_HINTS.get(state["prediction"], "")

    try:
        result_lists = []

        if question:
            by_question = rag_client.search(question, top_k=TOP_K)
            # Gate: a question unrelated to cardiology gets no context at all,
            # so the LLM is never invited to answer it.
            if not by_question or by_question[0]["score"] < MIN_QUESTION_SCORE:
                print("KnowledgeRAG-Agent: question is outside the guideline scope")
                return {"medical_context": NO_CONTEXT, "sources": []}
            result_lists.append(by_question)

        if hint:
            result_lists.append(rag_client.search(f"{hint} {question}".strip(), top_k=TOP_K))

        results = _fuse(result_lists, TOP_K)
    except Exception as exc:  # vector-db down, index missing, model not loaded...
        print(f"KnowledgeRAG-Agent: retrieval failed ({exc})")
        return {"medical_context": NO_CONTEXT, "sources": []}

    if not results:
        return {"medical_context": NO_CONTEXT, "sources": []}

    return {
        "medical_context": rag_client.format_context(results),
        "sources": [f"{r['source']} p.{r['page']}" for r in results],
    }
