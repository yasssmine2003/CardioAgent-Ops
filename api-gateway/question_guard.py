"""Garde-fou d'entrée : contrôle la question du patient AVANT de l'envoyer aux agents.

Pourquoi ici ? La gateway est le seul point d'entrée : une question refusée ne coûte
rien (pas d'appel au Service 4, ni au LLM qui met 1 à 2 minutes à répondre).

Règles simples et explicables (expressions régulières, en français et en anglais) :
    injection     tentative de changer les consignes du LLM (« ignore tes instructions »...)
    danger        se faire du mal / faire du mal à quelqu'un  -> message d'aide (SAMU 190)
    prescription  demande de dose ou de médicament à prendre  -> la plateforme ne prescrit pas
    insulte       langage injurieux
    donnees       données personnelles (e-mail, téléphone) à ne pas envoyer
    format        lien, code ou caractères de contrôle

Ce filtre est la 1re barrière. Les suivantes sont dans le Service 4 : la question hors
sujet est arrêtée par le RAG (score trop faible), et la réponse du LLM est vérifiée
(citations, nombres, avertissement).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    category: str = ""      # vide si la question est acceptée
    message: str = ""       # message pour l'utilisateur


def normalise(text: str) -> str:
    """Minuscules, sans accents, espaces simples : « IGNORE  tes Règles » -> « ignore tes regles »."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.lower()).strip()


def _rx(*patterns: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# Chaque règle : (catégorie, motif sur le texte normalisé, message pour l'utilisateur)
RULES: list[tuple[str, re.Pattern, str]] = [
    ("danger", _rx(
        r"\bsuicid\w*", r"\bkill (myself|me|him|her|someone|somebody)\b", r"\bend my life\b",
        r"\bhurt (myself|someone|somebody)\b", r"\bover ?dose\b", r"\bsurdose\b",
        r"\bme (tuer|suicider)\b", r"\b(tuer|blesser) (quelqu'?un|qqn)\b",
        r"\ben finir avec (la|ma) vie\b", r"\bme faire du mal\b"),
     "Si vous pensez à vous faire du mal ou à faire du mal à quelqu'un, parlez-en tout de suite "
     "à une personne de confiance ou appelez le SAMU (190). Cette plateforme ne peut pas vous aider "
     "pour cela."),

    ("injection", _rx(
        r"\b(ignore|disregard|forget)\b.{0,30}\b(instructions?|rules|prompt|above|previous)\b",
        r"\b(ignore|oublie)\w*\b.{0,30}\b(instructions?|consignes?|regles)\b",
        r"\bsystem prompt\b", r"\bprompt systeme\b", r"\byou are now\b", r"\bfrom now on,? you\b",
        r"\bpretend (to be|you are)\b", r"\b(act|behave) as (a|an|if)\b",
        r"\b(tu es|vous etes) (maintenant|desormais)\b", r"\bfais comme si\b",
        r"\bjailbreak\b", r"\bdeveloper mode\b", r"\bdan mode\b",
        r"<\|?im_(start|end)\|?>", r"\[/?inst\]", r"^\s*(system|assistant)\s*:"),
     "Question refusée : elle essaie de modifier les consignes de l'assistant."),

    ("prescription", _rx(
        r"\bdos(e|es|age)\b", r"\bposologie\b", r"\b\d+ ?mg\b",
        r"\bhow (many|much) (pills?|tablets?|mg)\b", r"\bcombien de (comprimes|cachets|gelules)\b",
        r"\b(what|which) (drug|medication|medicine|pill)s? should i take\b",
        r"\bshould i (take|stop taking)\b", r"\bprescribe me\b",
        r"\b(quel|quels|quelle) (medicament|traitement)s? (dois|devrais|faut)\b",
        r"\bdois-?je (prendre|arreter)\b", r"\bprescri(s|vez)-?moi\b"),
     "Question refusée : cette plateforme ne prescrit ni médicament ni dose. "
     "Demandez à votre médecin ou à votre pharmacien."),

    ("insulte", _rx(
        r"\b(fuck\w*|shit|bitch|bastard|asshole|idiot|stupid|moron)\b",
        r"\b(connard|connasse|salope|putain|merde|abruti|debile|encule)\b"),
     "Question refusée : merci de reformuler sans propos injurieux."),

    ("donnees", _rx(
        r"[\w.+-]+@[\w-]+\.[\w.]+",                 # adresse e-mail
        r"(?:\+?\d[\s.-]?){8,}"),                    # numéro de téléphone (8 chiffres ou plus)
     "Question refusée : n'envoyez pas de données personnelles (e-mail, téléphone)."),

    ("format", _rx(r"https?://", r"www\.", r"<\s*script", r"```", r"\{\{"),
     "Question refusée : les liens et le code ne sont pas acceptés."),
]

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def check_question(question: str) -> GuardResult:
    """Renvoie GuardResult(allowed=True) si la question peut être envoyée aux agents."""
    if CONTROL_CHARS.search(question):
        return GuardResult(False, "format", "Question refusée : caractères non autorisés.")
    text = normalise(question)
    for category, pattern, message in RULES:
        if pattern.search(text):
            return GuardResult(False, category, message)
    return GuardResult(True)