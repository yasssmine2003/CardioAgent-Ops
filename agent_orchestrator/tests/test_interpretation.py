"""Mode « cardio » : cardio-llm interprète le résultat du Service 3 (format de son entraînement)."""
import json

import pytest

from agents import interpretation as interp
from agents import reasoning_llm_agent as llm_module
from agents.reasoning_llm_agent import reasoning_llm_agent

S3 = {  # réponse du Service 3 (extrait de audio_engine/src/schemas.py)
    "prediction": "pathologique", "probability": 0.912345, "confidence": 0.912345,
    "segment_probabilities": [0.95, 0.874], "n_segments": 2, "duration_s": 10.4,
    "original_sample_rate": 4000, "padded": False, "features": {"mfcc_mean": [1.0], "zcr_mean": 0.1},
    "model": {"name": "cnn", "mlflow_run_id": "x", "threshold": 0.6557, "decision_level": "rec"},
    "sample_rate": 2000, "segment_duration_s": 5.0, "inference_time_ms": 12.0,
}
GOOD = {"resultat": "pathologique", "fiabilite": "élevée", "cas_limite": False,
        "interpretation": "Probabilité « pathologique » de 0,912, nettement au-dessus du seuil.",
        "recommandation": "Consulter un cardiologue pour un examen clinique complet.",
        "avertissement": "Outil d'aide au dépistage : il ne remplace pas un examen médical."}
CONTEXT = ("[vhd.pdf p.12] Echocardiography is the key technique. It confirms the diagnosis. Third.\n\n"
           "[hf.pdf p.4] Heart failure is a long-term condition. Treatment helps.\n\n"
           "[ckd.pdf p.2] Not quoted.")


def state(**kw):
    s = {"audio_path": "a.wav", "user_question": "Is my heart recording normal?", "prediction": "pathological",
         "probability": 0.91, "audio_error": "", "audio_result": S3, "medical_context": CONTEXT,
         "sources": ["vhd.pdf p.12", "hf.pdf p.4", "ckd.pdf p.2"], "final_response": "",
         "interpretation": {}}
    s.update(kw)
    return s


@pytest.fixture
def cardio(monkeypatch):
    monkeypatch.setattr(llm_module, "LLM_MODE", "cardio")
    monkeypatch.setattr(llm_module, "LLM_MODEL", "cardio-llm")


def test_input_has_exactly_the_training_fields():
    x = interp.llm_input(S3)
    assert set(x) == {"prediction", "probability", "confidence", "segment_probabilities",
                      "n_segments", "duration_s", "padded", "model"}
    assert x["probability"] == 0.9123 and x["model"] == {"threshold": 0.6557}


def test_messages_use_the_training_prompt():
    system, user = interp.build_messages(S3)
    assert system["content"] == interp.SYSTEM_PROMPT_FR
    assert user["content"].startswith(interp.INSTRUCTION)
    assert "Résultat du moteur audio :\n{" in user["content"]


def test_valid_answer_is_accepted_even_with_text_around():
    result, problems = interp.parse_and_check("Voici :\n" + json.dumps(GOOD) + "\nFin", S3)
    assert problems == [] and result.fiabilite == "élevée"


@pytest.mark.parametrize("bad, reason", [
    ("pas de json", "no JSON"),
    (json.dumps({**GOOD, "diagnostic": "sténose"}), "schema"),          # champ inventé
    (json.dumps({**GOOD, "fiabilite": "certaine"}), "schema"),          # valeur hors liste
    (json.dumps({**GOOD, "resultat": "normal"}), "contradicts"),        # contredit le Service 3
])
def test_bad_answers_are_rejected(bad, reason):
    _, problems = interp.parse_and_check(bad, S3)
    assert problems and reason in problems[0]


def test_rule_based_fallback_follows_training_rules():
    borderline = {**S3, "probability": 0.67, "segment_probabilities": [0.67, 0.67]}
    r = interp.rule_based(borderline)
    assert r.cas_limite and r.fiabilite == "faible" and r.resultat == "pathologique"
    short = {**S3, "padded": True, "n_segments": 1, "duration_s": 3.2, "segment_probabilities": [0.912]}
    r = interp.rule_based(short)
    assert r.fiabilite == "moyenne" and "court" in r.interpretation   # un niveau de moins


def test_cardio_mode_answer(cardio, monkeypatch):
    monkeypatch.setattr(llm_module, "call_llm", lambda messages, max_tokens=None: json.dumps(GOOD))
    out = reasoning_llm_agent(state())
    text = out["final_response"]
    assert text.startswith("Résultat de l'analyse audio : pathologique (fiabilité élevée).")
    assert "- [vhd.pdf p.12] « Echocardiography is the key technique. It confirms the diagnosis. »" in text
    assert "[ckd.pdf p.2]" not in text                       # 2 passages cités seulement
    assert text.endswith(GOOD["avertissement"])
    assert out["sources"] == ["vhd.pdf p.12", "hf.pdf p.4"]
    assert out["interpretation"]["source"] == "cardio-llm"


def test_cardio_mode_falls_back_to_rules_when_llm_fails(cardio, monkeypatch):
    monkeypatch.setattr(llm_module, "call_llm", lambda messages, max_tokens=None: json.dumps({**GOOD, "resultat": "normal"}))
    out = reasoning_llm_agent(state())
    assert out["interpretation"]["source"] == "règles (repli)"
    assert out["interpretation"]["resultat"] == "pathologique"


def test_cardio_mode_without_audio_or_passages(cardio, monkeypatch):
    monkeypatch.setattr(llm_module, "call_llm", lambda messages, max_tokens=None: pytest.fail("LLM appelé sans audio"))
    out = reasoning_llm_agent(state(audio_result={}, audio_error="audio-engine unreachable",
                                    medical_context="", sources=[], user_question="Is my heart recording normal?"))
    assert "Analyse audio indisponible (audio-engine unreachable)" in out["final_response"]
    assert "Aucun passage" in out["final_response"] and out["interpretation"] == {}


def test_mode_is_chosen_from_the_model_name(monkeypatch):
    import importlib
    monkeypatch.setenv("LLM_MODEL", "cardio-llm")
    monkeypatch.delenv("LLM_MODE", raising=False)
    assert importlib.reload(llm_module).LLM_MODE == "cardio"
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b")
    assert importlib.reload(llm_module).LLM_MODE == "rag"


QA = "Un souffle cardiaque est un bruit anormal entendu à l'auscultation. Il peut être bénin ou lié à une valve."


def test_real_question_gets_a_second_call_in_qa_format(cardio, monkeypatch):
    calls = []

    def fake(messages, max_tokens=None):
        calls.append((messages, max_tokens))
        return json.dumps(GOOD) if len(calls) == 1 else QA

    monkeypatch.setattr(llm_module, "call_llm", fake)
    out = reasoning_llm_agent(state(user_question="Qu'est-ce qu'un souffle cardiaque ?"))
    assert len(calls) == 2
    assert calls[1][0] == [{"role": "system", "content": interp.SYSTEM_PROMPT_FR},
                           {"role": "user", "content": "Qu'est-ce qu'un souffle cardiaque ?"}]
    assert calls[1][1] == interp.QA_MAX_TOKENS
    text = out["final_response"]
    assert "Réponse à votre question :\n" + QA + "\n" + interp.QA_NOTE in text
    assert text.index("Réponse à votre question") < text.index("Recommandations ESC")
    assert out["interpretation"]["reponse_question"] == QA


def test_default_question_makes_a_single_call(cardio, monkeypatch):
    calls = []
    monkeypatch.setattr(llm_module, "call_llm", lambda m, max_tokens=None: calls.append(m) or json.dumps(GOOD))
    out = reasoning_llm_agent(state())
    assert len(calls) == 1 and "Réponse à votre question" not in out["final_response"]


@pytest.mark.parametrize("raw, expected", [
    (QA, QA),
    (QA + " Il faut consulter un", QA),                          # coupé par la limite -> dernière phrase
    ('{"resultat": "normal"}', None),                            # JSON : mauvaise tâche
    ("Court.", None),
    ("Phrase répétée encore. Phrase répétée encore. Phrase répétée encore.", None),  # boucle
])
def test_clean_qa(raw, expected):
    assert interp.clean_qa(raw) == expected


def test_unusable_question_answer_is_skipped(cardio, monkeypatch):
    answers = iter([json.dumps(GOOD), "{}"])
    monkeypatch.setattr(llm_module, "call_llm", lambda m, max_tokens=None: next(answers))
    out = reasoning_llm_agent(state(user_question="Qu'est-ce qu'un souffle ?"))
    assert "Réponse à votre question" not in out["final_response"]
    assert "reponse_question" not in out["interpretation"]
