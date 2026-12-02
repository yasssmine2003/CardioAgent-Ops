import pytest
from pydantic import ValidationError

from agents.guardrails import (
    DISCLAIMER, NOT_COVERED, UNSUPPORTED_FALLBACK, AgentAnswer,
    check_grounding, normalise, validate_answer,
)

SOURCES = ["ehaf194.pdf p.12", "ehad193 (1).pdf p.14"]
CONTEXT = (
    "[ehaf194.pdf p.12] Intervention is recommended in symptomatic patients with severe "
    "aortic stenosis (mean gradient >=40 mmHg or Vmax >=4.0 m/s).\n\n"
    "[ehad193 (1).pdf p.14] Antibiotic prophylaxis is recommended only in high-risk patients."
)
GOOD = (
    "Intervention is recommended in symptomatic patients with severe aortic stenosis "
    "[ehaf194.pdf p.12]. A mean gradient of 40 mmHg or Vmax 4.0 m/s is used [ehaf194.pdf p.12]. "
    + DISCLAIMER
)


def test_grounded_answer_passes():
    result = validate_answer(GOOD, SOURCES, CONTEXT)
    assert result.grounded and result.problems == []
    assert result.sources == ["ehaf194.pdf p.12"]


def test_unknown_citation_is_rejected():
    bad = GOOD.replace("ehaf194.pdf p.12", "ehaf194.pdf p.99", 1)
    assert any("citation not in retrieved" in p for p in check_grounding(bad, SOURCES, CONTEXT))


def test_answer_without_citation_is_rejected():
    assert "no citation" in check_grounding("Intervention helps. " + DISCLAIMER, SOURCES, CONTEXT)


def test_invented_number_is_rejected():
    bad = "Intervention is recommended above a gradient of 55 mmHg [ehaf194.pdf p.12]. " + DISCLAIMER
    assert any("55" in p for p in check_grounding(bad, SOURCES, CONTEXT))


def test_audio_probability_is_an_allowed_number():
    text = ("The audio analysis classified the recording as pathological (0.91). "
            "Antibiotic prophylaxis is recommended only in high-risk patients "
            "[ehad193 (1).pdf p.14]. " + DISCLAIMER)
    assert check_grounding(text, SOURCES, CONTEXT, allowed_numbers=("0.91",)) == []


def test_audio_result_must_not_name_a_condition():
    bad = ("The audio recording indicates severe aortic stenosis [ehaf194.pdf p.12]. " + DISCLAIMER)
    assert "audio result linked to a specific condition" in check_grounding(bad, SOURCES, CONTEXT)


def test_normalise_collapses_repeated_disclaimers():
    messy = f"{DISCLAIMER} Text [ehaf194.pdf p.12]. {DISCLAIMER} More. {DISCLAIMER}"
    fixed = normalise(messy)
    assert fixed.count(DISCLAIMER) == 1 and fixed.endswith(DISCLAIMER)


def test_refusal_needs_no_citation():
    refusal = f"{NOT_COVERED} {DISCLAIMER}"
    assert check_grounding(refusal, SOURCES, CONTEXT) == []


def test_unsupported_answer_is_replaced_by_safe_fallback():
    result = validate_answer("Take antibiotics always. " + DISCLAIMER, SOURCES, CONTEXT)
    assert not result.grounded
    assert result.answer == UNSUPPORTED_FALLBACK and result.problems


def test_schema_rejects_empty_answer():
    with pytest.raises(ValidationError):
        AgentAnswer(answer="", grounded=True)
