"""Schéma Pydantic de la réponse de /analyze_pcg : ce que la plateforme renvoie au client.

Les champs answer, sources, prediction, probability et audio_error viennent de l'événement
« final » du Service 4 ; analysis_id, filename, question, stages et duration_s sont ajoutés
par la gateway.
"""
from typing import Literal

from pydantic import BaseModel, Field


class Stage(BaseModel):
    """Un agent du Service 4 qui a terminé son travail."""
    agent: str
    status: str


class AnalysisResult(BaseModel):
    analysis_id: str = Field(description="Identifiant unique de l'analyse (nom du fichier gardé)")
    filename: str
    question: str
    prediction: Literal["normal", "pathological", "unavailable"]
    probability: float = Field(ge=0, le=1, description="Probabilité « pathologique » (Service 3)")
    audio_error: str = Field(default="", description="Vide si le Service 3 a répondu")
    answer: str = Field(min_length=1, description="Explication des agents (Service 4)")
    sources: list[str] = Field(default_factory=list, description="Passages des recommandations ESC cités")
    interpretation: dict = Field(default_factory=dict,
                                 description="Interprétation JSON du résultat audio par cardio-llm (vide en mode rag)")
    stages: list[Stage] = Field(default_factory=list, description="Agents exécutés, dans l'ordre")
    duration_s: float = Field(ge=0)
