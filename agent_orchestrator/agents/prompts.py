"""Prompts for the ReasoningLLM-Agent.

Design note (measured with qwen2.5:3b): putting a literal refusal sentence in the
system prompt made the model copy it for EVERY question, even answerable ones.
The prompt therefore describes the behaviour ("say what is missing") instead of
dictating a refusal string. Off-topic questions never reach the model: they are
stopped upstream by the relevance gate in knowledge_rag_agent.
"""

# {example_tag} is replaced by a tag that was really retrieved: with a fixed example
# (e.g. [ehad193 (1).pdf p.14]) the fine-tuned cardio-llm copied it even when that
# passage was not retrieved, and the guardrail rejected the answer.
SYSTEM_PROMPT = """You are a cardiology decision-support assistant. Write a short \
answer for a patient using ONLY the CONTEXT passages (European Society of \
Cardiology guideline excerpts).
- Summarise what the passages say that relates to the question, and cite each \
statement with the passage tag exactly as written in the CONTEXT, for example [{example_tag}]. \
Use only tags that appear in the CONTEXT.
- If the passages do not fully answer the question, say in one sentence what is missing.
- Never add knowledge from outside the CONTEXT, and never invent numbers or drug names.
- Only recommend or advise what a passage explicitly states. Do not draw \
conclusions the passages do not state.
- The AUDIO RESULT only says whether a heart-sound recording sounded normal or \
abnormal. It does NOT identify any condition: never name a disease, murmur or valve \
problem because of it, and never treat the patient as having one. Mention it at \
most in one short sentence.
- Maximum 6 sentences.
- End with: "This AI result is not a medical diagnosis. Please consult a cardiologist."
"""

USER_TEMPLATE = """AUDIO RESULT: {prediction} (probability of pathological sound: {probability:.2f})

QUESTION: {question}

CONTEXT:
{context}
"""

# Returned without calling the LLM when nothing relevant was retrieved.
NO_CONTEXT_ANSWER = (
    "The retrieved guidelines do not contain enough information to answer this. "
    "This AI result is not a medical diagnosis. Please consult a cardiologist."
)