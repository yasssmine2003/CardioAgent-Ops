"""Débogage : afficher la réponse BRUTE du LLM et la raison du refus par le garde-fou.

À lancer DANS le conteneur agent-orchestrator (il a accès à vector-db et llm-server) :
    docker cp debug_llm.py agent-orchestrator:/app/debug_llm.py
    docker exec agent-orchestrator python debug_llm.py "Is my heart recording normal?"

Le résultat audio est simulé (pathological, 0.91) pour ne tester que RAG + LLM + garde-fou.
"""
import sys

from agents.guardrails import check_grounding, normalise
from agents.knowledge_rag_agent import knowledge_rag_agent
from agents.prompts import SYSTEM_PROMPT, USER_TEMPLATE
from agents.reasoning_llm_agent import LLM_MODEL, call_llm

question = sys.argv[1] if len(sys.argv) > 1 else "Is my heart recording normal?"
probability = 0.91
state = {"audio_path": "", "user_question": question, "prediction": "pathological",
         "probability": probability, "audio_error": "", "medical_context": "",
         "sources": [], "final_response": ""}

state.update(knowledge_rag_agent(state))                       # 1. recherche RAG (Service 2)
print("Modèle :", LLM_MODEL)
print("Passages trouvés :", state["sources"])

user = USER_TEMPLATE.format(prediction=state["prediction"], probability=probability,
                            question=question, context=state["medical_context"])
raw = call_llm([{"role": "system", "content": SYSTEM_PROMPT},  # 2. même appel que l'agent
                {"role": "user", "content": user}])
print("\n===== RÉPONSE BRUTE DU LLM =====\n" + raw)

problems = check_grounding(normalise(raw), state["sources"], state["medical_context"],
                           allowed_numbers=(f"{probability:.2f}", f"{probability:.1f}"))
print("\n===== GARDE-FOU =====")
print(*(problems or ["aucun problème : réponse acceptée"]), sep="\n")