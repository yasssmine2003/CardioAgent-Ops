"""Interprétation du résultat audio par le LLM fine-tuné cardio-llm (Service 1).

cardio-llm a été entraîné (llm_finetuning/, QLoRA de Qwen2.5-7B) sur une tâche précise :
    entrée  : la sortie JSON du Service 3 (probabilité, seuil, probabilités par segment...)
    sortie  : un JSON en français {resultat, fiabilite, cas_limite, interpretation,
              recommandation, avertissement}
Sur cette tâche il produit 100 % de JSON valides (évaluation du Service 1). On l'interroge
donc EXACTEMENT dans ce format, au lieu de lui demander une réponse RAG en anglais
(format jamais vu à l'entraînement, refusé par le garde-fou lors des tests d'intégration).

Garde-fous :
    1. schéma Pydantic strict (aucun champ en plus ou en moins, valeurs fermées) ;
    2. cohérence : le LLM ne peut pas contredire le verdict du Service 3 ;
    3. si le LLM échoue, une interprétation est calculée par les MÊMES règles que celles
       qui ont servi à écrire les exemples d'entraînement (llm_finetuning/scripts/
       make_service3_examples.py) : la réponse reste correcte, et sa source est indiquée.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Textes identiques à ceux de l'entraînement (llm_finetuning/scripts/build_dataset.py)
SYSTEM_PROMPT_FR = (
    "Tu es l'assistant médical de la plateforme CardioAgent, spécialisé en cardiologie et en "
    "auscultation cardiaque. Tu réponds de façon exacte et prudente, sans inventer d'information. "
    "Quand on te donne un résultat du moteur audio, tu réponds uniquement avec le JSON demandé. "
    "Sinon, tu réponds dans la langue de la question. Tu ne poses pas de diagnostic définitif et "
    "tu ne prescris pas de traitement."
)
INSTRUCTION = ("Interprète le résultat suivant du moteur audio CardioAgent et réponds uniquement "
               "avec le JSON demandé.")
WARNING = "Outil d'aide au dépistage : il ne remplace pas un examen médical."

# Questions-réponses : même format que MedQuAD / MedMCQA à l'entraînement (la question seule)
QA_MAX_TOKENS = 220            # réponse courte : ≈ 1 min sur CPU, et pas de boucle de répétition
QA_NOTE = "(Réponse générale du modèle cardio-llm, non vérifiée par les recommandations ESC.)"
DEFAULT_QUESTIONS = {"is my heart recording normal?", "mon enregistrement cardiaque est-il normal ?"}

# Règles de l'entraînement (make_service3_examples.py)
BORDERLINE = 0.05
CLEAR = 0.20
LEVELS = ["faible", "moyenne", "élevée"]


class InterpretationLLM(BaseModel):
    """Même schéma que llm_finetuning/src/schemas.py."""
    model_config = ConfigDict(extra="forbid")

    resultat: Literal["normal", "pathologique"]
    fiabilite: Literal["faible", "moyenne", "élevée"]
    cas_limite: bool
    interpretation: str = Field(min_length=10)
    recommandation: str = Field(min_length=10)
    avertissement: str = Field(min_length=10)


def llm_input(audio_result: dict) -> dict:
    """Les champs de la sortie du Service 3 que le modèle a vus à l'entraînement."""
    return {
        "prediction": audio_result["prediction"],
        "probability": round(float(audio_result["probability"]), 4),
        "confidence": round(float(audio_result["confidence"]), 4),
        "segment_probabilities": [round(float(p), 4) for p in audio_result["segment_probabilities"]],
        "n_segments": int(audio_result["n_segments"]),
        "duration_s": round(float(audio_result["duration_s"]), 2),
        "padded": bool(audio_result["padded"]),
        "model": {"threshold": round(float(audio_result["model"]["threshold"]), 4)},
    }


def build_messages(audio_result: dict) -> list[dict]:
    content = f"{INSTRUCTION}\n\nRésultat du moteur audio :\n{json.dumps(llm_input(audio_result), ensure_ascii=False)}"
    return [{"role": "system", "content": SYSTEM_PROMPT_FR}, {"role": "user", "content": content}]


def needs_qa(question: str) -> bool:
    """La question par défaut est déjà couverte par l'interprétation : pas de 2ᵉ appel."""
    return bool(question.strip()) and question.strip().lower() not in DEFAULT_QUESTIONS


def build_qa_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT_FR}, {"role": "user", "content": question.strip()}]


def clean_qa(text: str) -> str | None:
    """Réponse libre acceptée si c'est du texte (pas du JSON), coupée à la dernière phrase complète."""
    text = text.strip()
    if len(text) < 20 or text.startswith("{"):
        return None
    if text[-1] not in ".!?»)":
        cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "), text.rfind(".\n"))
        if cut == -1:
            return None
        text = text[:cut + 1]
    sentences = [x.strip() for x in text.replace("\n", " ").split(". ") if x.strip()]
    if len(sentences) != len(set(sentences)):          # phrase répétée = boucle de génération
        return None
    return text


def parse_and_check(text: str, audio_result: dict) -> tuple[InterpretationLLM | None, list[str]]:
    """Valide la réponse du LLM. Renvoie (interprétation, problèmes) ; problèmes vide = acceptée."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, ["no JSON object in the answer"]
    try:
        interp = InterpretationLLM.model_validate(json.loads(text[start:end + 1]))
    except (ValueError, ValidationError) as exc:
        return None, [f"invalid JSON or schema: {type(exc).__name__}"]
    if interp.resultat != audio_result["prediction"]:
        return interp, [f"resultat '{interp.resultat}' contradicts Service 3 "
                        f"('{audio_result['prediction']}')"]
    return interp, []


def fr(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def rule_based(audio_result: dict) -> InterpretationLLM:
    """Interprétation calculée par les règles de l'entraînement (repli si le LLM échoue)."""
    x = llm_input(audio_result)
    p, thr, n = x["probability"], x["model"]["threshold"], x["n_segments"]
    gap = abs(p - thr)
    pathological = x["prediction"] == "pathologique"
    borderline = gap < BORDERLINE
    level = 0 if borderline else (1 if gap < CLEAR else 2)
    if x["padded"]:
        level = max(level - 1, 0)
    side = "au-dessus" if pathological else "en dessous"
    parts = [f"Probabilité « pathologique » de {fr(p, 3)}, {side} du seuil de décision "
             f"({fr(thr, 3)}), écart de {fr(gap)}."]
    if borderline:
        parts.append("Le résultat est très proche du seuil : il s'agit d'un cas limite.")
    if x["padded"]:
        parts.append(f"Enregistrement court ({fr(x['duration_s'], 1)} s), complété par répétition : "
                     "la fiabilité est réduite.")
    else:
        parts.append(f"Décision prise sur {n} segment(s) de 5 s.")
    above = sum(s >= thr for s in x["segment_probabilities"])
    if n >= 2 and 0 < above < n:
        parts.append(f"Les segments ne sont pas d'accord entre eux ({above} sur {n} au-dessus du seuil).")
    if borderline:
        reco = "Résultat à confirmer : refaire l'enregistrement et faire vérifier par un médecin."
    elif pathological:
        reco = "Consulter un cardiologue pour un examen clinique complet."
    elif level == 2:
        reco = ("Aucune anomalie détectée par l'outil. En cas de symptômes (essoufflement, douleur "
                "thoracique, palpitations), consulter un médecin.")
    else:
        reco = "Résultat probablement normal ; un contrôle médical est conseillé en cas de symptômes."
    if x["padded"]:
        reco += " Un enregistrement plus long (au moins 10 s) améliorerait la fiabilité."
    return InterpretationLLM(resultat=x["prediction"], fiabilite=LEVELS[level], cas_limite=borderline,
                             interpretation=" ".join(parts), recommandation=reco, avertissement=WARNING)


def format_answer(interp: InterpretationLLM | None, passages: list[tuple[str, str]],
                  audio_error: str, qa: str | None = None) -> str:
    """Texte final pour le patient : interprétation (cardio-llm) + passages ESC (RAG) + avertissement."""
    lines = []
    if interp is not None:
        lines.append(f"Résultat de l'analyse audio : {interp.resultat} (fiabilité {interp.fiabilite}).")
        if interp.cas_limite:
            lines.append("Cas limite : le résultat est proche du seuil de décision.")
        lines += [interp.interpretation, f"Recommandation : {interp.recommandation}"]
    else:
        lines.append(f"Analyse audio indisponible ({audio_error or 'raison inconnue'}).")
    if qa:
        lines += ["", "Réponse à votre question :", qa, QA_NOTE]
    lines.append("")
    if passages:
        lines.append("Recommandations ESC en lien avec votre question :")
        lines += [f"- [{tag}] « {excerpt} »" for tag, excerpt in passages]
    else:
        lines.append("Aucun passage des recommandations ESC ne correspond à votre question.")
    lines += ["", interp.avertissement if interp is not None else WARNING]
    return "\n".join(lines)
