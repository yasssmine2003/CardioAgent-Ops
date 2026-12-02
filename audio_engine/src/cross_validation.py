"""Validation croisée (k-fold) : la performance du modèle est-elle stable ou due au hasard du découpage ?

Principe :
    - on réunit train + validation (le TEST reste mis de côté, jamais utilisé ici) ;
    - on les coupe en K parts (« folds ») PAR ENREGISTREMENT et PAR PATIENT (group_id),
      en gardant la même proportion source × label dans chaque part ;
    - K fois : on entraîne sur K-1 parts et on évalue sur la part restante ;
    - on rapporte la moyenne ± l'écart-type des K scores.

Hyperparamètres : ceux retenus à l'étape 4 (aucun réglage refait ici). Pour les réseaux, le
nombre d'époques est fixé à la meilleure époque trouvée (pas d'arrêt anticipé, car il n'y a
pas d'ensemble de validation séparé dans chaque fold).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from src.config import RANDOM_SEED
from src.evaluation import aggregate_by_recording

N_FOLDS = 5                       # valeur par défaut ; confirmée par scripts/choose_k.py
K_CANDIDATES = (3, 5, 7, 10)      # valeurs de k comparées par scripts/choose_k.py
K_TOLERANCE = 0.005               # écart d'AUC moyenne jugé négligeable

# Réglage retenu pour chaque modèle à l'étape 4 (+ époques = meilleure époque trouvée)
BEST_CONFIGS: dict[str, dict] = {
    "decision_tree": {"max_depth": 5, "min_samples_leaf": 20},
    "svm": {"C": 1.0, "gamma": "scale"},
    "cnn": {"learning_rate": 1e-3, "dropout": 0.3, "epochs": 19},
    "resnet18": {"learning_rate": 1e-3, "dropout": 0.3, "freeze_backbone": True, "epochs": 3},
    "transformer_cnn": {"learning_rate": 3e-4, "dropout": 0.1, "epochs": 7},
}


def assign_folds(meta: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = RANDOM_SEED) -> np.ndarray:
    """Numéro de fold (0..K-1) de chaque segment.

    Le découpage se fait sur les ENREGISTREMENTS (un audio = une ligne), groupés par patient
    (group_id) et stratifiés par source × label ; tous les segments d'un audio suivent son fold.
    """
    recordings = meta.drop_duplicates("path").reset_index(drop=True)
    strata = recordings["source"].astype(str) + "_" + recordings["label"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of_recording = {}
    for fold, (_, idx) in enumerate(splitter.split(recordings, strata, groups=recordings["group_id"])):
        fold_of_recording.update({path: fold for path in recordings.loc[idx, "path"]})
    return meta["path"].map(fold_of_recording).to_numpy()


def check_folds(meta: pd.DataFrame, folds: np.ndarray) -> None:
    """Erreur si un patient (group_id) ou un enregistrement se retrouve dans deux folds."""
    df = pd.DataFrame({"group_id": meta["group_id"], "path": meta["path"], "fold": folds})
    for key in ("group_id", "path"):
        leaking = (df.groupby(key)["fold"].nunique() > 1).sum()
        if leaking:
            raise ValueError(f"Fuite : {leaking} {key} dans plusieurs folds")


def recall_at_specificity(y_true: np.ndarray, y_proba: np.ndarray, min_specificity: float) -> float:
    """Meilleur Recall pathologique possible en gardant une spécificité >= min_specificity.

    Lu sur la courbe ROC : indépendant du seuil choisi, donc comparable d'un fold à l'autre.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ok = fpr <= 1 - min_specificity + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def fold_metrics(y_true: np.ndarray, y_proba: np.ndarray, meta: pd.DataFrame) -> dict[str, float]:
    """Métriques d'un fold, indépendantes du seuil : par segment et par enregistrement."""
    rec_y, rec_p = aggregate_by_recording(meta, y_proba)
    return {
        "auc": roc_auc_score(y_true, y_proba),
        "recall_at_spec70": recall_at_specificity(y_true, y_proba, 0.70),
        "recall_at_spec80": recall_at_specificity(y_true, y_proba, 0.80),
        "rec_auc": roc_auc_score(rec_y, rec_p),
        "rec_recall_at_spec80": recall_at_specificity(rec_y, rec_p, 0.80),
    }


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par modèle : moyenne et écart-type de chaque métrique sur les folds."""
    metrics = [c for c in results.columns if c not in ("model", "fold")]
    summary = results.groupby("model", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary.sort_values("auc_mean", ascending=False).reset_index()


def choose_k(stats: pd.DataFrame, tolerance: float = K_TOLERANCE) -> int:
    """Plus petit k dont l'AUC moyenne est à moins de `tolerance` de celle du plus grand k testé.

    Idée : plus k est grand, plus chaque modèle s'entraîne sur une grande part des données
    ((k-1)/k), donc l'estimation est moins pessimiste, mais le calcul coûte k entraînements.
    Quand l'AUC moyenne ne bouge presque plus en augmentant k, l'estimation a « convergé » :
    on garde le plus petit k (le moins coûteux) qui y est déjà.

    stats : une ligne par k, colonnes « k » et « auc_mean » (pour le modèle de référence).
    """
    stats = stats.sort_values("k")
    reference = stats["auc_mean"].iloc[-1]
    converged = stats[(stats["auc_mean"] - reference).abs() <= tolerance]
    return int(converged["k"].iloc[0])