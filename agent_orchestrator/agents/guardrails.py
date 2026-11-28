"""Anti-hallucination guardrails for the ReasoningLLM-Agent (Pydantic v2).

The same checks are used (1) at runtime on every generated answer and (2) by
llm_finetuning/ to filter the training data, so what the model is trained on is
exactly what the platform accepts.
"""
import re

from pydantic import BaseModel, Field

DISCLAIMER = "This AI result is not a medical diagnosis. Please consult a cardiologist."
NOT_COVERED = "The retrieved guidelines do not contain enough information to answer this."
UNSUPPORTED_FALLBACK = (
    "I could not produce an answer that is fully supported by the retrieved "
    "guideline passages. " + DISCLAIMER
)

TAG_RE = re.compile(r"\[([^\[\]]+?\.pdf p\.\d+)\]")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# An answer must never present a specific condition as a finding of the audio analysis.
CONDITION_WORDS = re.compile(
    r"stenosis|regurgitation|murmur|endocarditis|heart failure|kidney|valv\w*\s+disease|"
    r"cardiomyopathy|arrhythmia|fibrillation",
    re.IGNORECASE,
)
AUDIO_WORDS = re.compile(r"\baudio\b|\brecording\b|\bsound analysis\b", re.IGNORECASE)

MAX_SENTENCES = 8


def normalise(answer: str) -> str:
    """Harmless repair: exactly one disclaimer, at the end."""
    body = answer.replace(DISCLAIMER, "").strip()
    body = re.sub(r"\s{2,}", " ", body)
    return f"{body} {DISCLAIMER}".strip()


def check_grounding(
    answer: str,
    sources: list[str],
    context: str,
    allowed_numbers: tuple[str, ...] = (),
) -> list[str]:
    """Return a list of problems (empty list = answer is acceptable)."""
    problems: list[str] = []
    allowed_sources = set(sources)

    # 1. every citation must be one of the retrieved passages
    cited = TAG_RE.findall(answer)
    for tag in cited:
        if tag not in allowed_sources:
            problems.append(f"citation not in retrieved passages: [{tag}]")

    # 2. a real answer must cite at least one passage
    is_refusal = NOT_COVERED in answer
    if sources and not is_refusal and not cited:
        problems.append("no citation")

    # 3. every number must come from the context (page numbers inside tags excluded)
    body = TAG_RE.sub(" ", answer.replace(DISCLAIMER, " "))
    context_numbers = set(NUMBER_RE.findall(context))
    for number in set(NUMBER_RE.findall(body)):
        if number not in context_numbers and number not in allowed_numbers:
            problems.append(f"number not found in context: {number}")

    # 4. the audio result never names a condition
    for sentence in SENTENCE_RE.split(body):
        if AUDIO_WORDS.search(sentence) and CONDITION_WORDS.search(sentence):
            problems.append("audio result linked to a specific condition")
            break

    # 5. exactly one disclaimer, at the end
    if answer.count(DISCLAIMER) != 1 or not answer.rstrip().endswith(DISCLAIMER):
        problems.append("disclaimer missing, repeated or not at the end")

    # 6. concise
    if len(SENTENCE_RE.split(answer.strip())) > MAX_SENTENCES + 1:
        problems.append("answer too long")

    return problems


class AgentAnswer(BaseModel):
    """Validated output schema of the ReasoningLLM-Agent."""

    answer: str = Field(min_length=1)
    sources: list[str] = Field(default_factory=list)
    grounded: bool
    problems: list[str] = Field(default_factory=list)


def validate_answer(
    raw_answer: str,
    sources: list[str],
    context: str,
    probability: float | None = None,
) -> AgentAnswer:
    """Normalise, check and package an LLM answer. Unsupported answers are replaced."""
    answer = normalise(raw_answer)
    allowed = (f"{probability:.2f}", f"{probability:.1f}") if probability is not None else ()
    problems = check_grounding(answer, sources, context, allowed_numbers=allowed)

    if problems:
        return AgentAnswer(answer=UNSUPPORTED_FALLBACK, sources=sources,
                           grounded=False, problems=problems)

    cited = [s for s in sources if f"[{s}]" in answer]
    return AgentAnswer(answer=answer, sources=cited, grounded=True, problems=[])
