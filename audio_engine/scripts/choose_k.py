"""Choix du nombre de folds k de la validation croisée, avec courbe enregistrée dans MLflow.

Pour chaque k de K_CANDIDATES (3, 5, 7, 10), on lance la validation croisée complète et on mesure :
    - l'AUC moyenne      : se stabilise quand k grandit (chaque modèle voit (k-1)/k des données) ;
    - l'écart-type       : la dispersion des scores d'un fold à l'autre ;
    - le temps de calcul : proportionnel à k (k entraînements).
Règle : le plus petit k dont l'AUC moyenne est à moins de 0,005 de celle de k = 10.

Usage (depuis audio_engine/) :
    python -m scripts.choose_k                              # SVM + CNN (le CNN : GPU recommandé)
    python -m scripts.choose_k --models svm decision_tree   # rapide, sur CPU

Sorties : data/reports/choose_k.csv, MLflow run « choose_k » (figure choose_k.png, paramètre chosen_k).
"""
from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

from scripts.cross_validate import ALL_MODELS, load_pool, run_cv
from src import config
from src.cross_validation import K_CANDIDATES, K_TOLERANCE, choose_k
from src.mlflow_tracking import log_figure, setup_mlflow

logger = logging.getLogger(__name__)


def stats_by_k(results: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (modèle, k) : AUC moyenne, écart-type, temps total."""
    return (results.groupby(["model", "k"])
            .agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"), time_s=("train_time_s", "sum"))
            .reset_index())


def plot_choose_k(stats: pd.DataFrame, chosen: int, reference_model: str) -> plt.Figure:
    """3 graphiques en fonction de k : AUC moyenne ± écart-type, écart-type, temps de calcul."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4))
    for name, s in stats.groupby("model", sort=False):
        s = s.sort_values("k")
        ax1.errorbar(s["k"], s["auc_mean"], yerr=s["auc_std"], marker="o", capsize=4, label=name)
        ax2.plot(s["k"], s["auc_std"], marker="o", label=name)
        ax3.plot(s["k"], s["time_s"] / 60, marker="o", label=name)
    ref = stats[stats["model"] == reference_model].sort_values("k")
    top = ref["auc_mean"].iloc[-1]
    ax1.axhspan(top - K_TOLERANCE, top + K_TOLERANCE, color="green", alpha=0.12,
                label=f"± {K_TOLERANCE} autour de k={ref['k'].iloc[-1]} ({reference_model})")
    for ax in (ax1, ax2, ax3):
        ax.axvline(chosen, ls="--", color="black", lw=0.9)
        ax.set_xticks(sorted(stats["k"].unique()))
        ax.set_xlabel("k (nombre de folds)")
        ax.legend(fontsize=8)
    ax1.set(title="AUC moyenne ± écart-type", ylabel="AUC (segments)")
    ax2.set(title="Dispersion entre folds", ylabel="écart-type de l'AUC")
    ax3.set(title="Coût de calcul", ylabel="temps total (min)")
    fig.suptitle(f"Choix de k : k = {chosen} retenu (plus petit k dont l'AUC a convergé)")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["svm", "cnn"], choices=ALL_MODELS)
    parser.add_argument("--ks", nargs="+", type=int, default=list(K_CANDIDATES))
    args = parser.parse_args()
    reference = "cnn" if "cnn" in args.models else args.models[0]     # le modèle déployé décide

    data = load_pool(args.models)
    setup_mlflow()
    rows = []
    with mlflow.start_run(run_name="choose_k"):
        mlflow.set_tags({"stage": "cross_validation", "family": "evaluation"})
        mlflow.log_params({"k_candidates": str(args.ks), "models": str(args.models),
                           "reference_model": reference, "tolerance": K_TOLERANCE})
        for k in args.ks:
            for name in args.models:
                rows += run_cv(name, k, data, log_to_mlflow=False)
            stats = stats_by_k(pd.DataFrame(rows))
            for _, s in stats[stats["k"] == k].iterrows():        # courbe dans MLflow : step = k
                mlflow.log_metrics({f"{s['model']}_auc_mean": s["auc_mean"],
                                    f"{s['model']}_auc_std": s["auc_std"],
                                    f"{s['model']}_time_s": s["time_s"]}, step=k)

        stats = stats_by_k(pd.DataFrame(rows))
        chosen = choose_k(stats[stats["model"] == reference])
        mlflow.log_param("chosen_k", chosen)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stats.to_csv(config.REPORTS_DIR / "choose_k.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "choose_k.csv"))
        log_figure(plot_choose_k(stats, chosen, reference), "choose_k.png")

    print("\n=== Choix de k ===")
    print(stats.round(4).to_string(index=False))
    print(f"\nk retenu : {chosen}  ->  python -m scripts.cross_validate --k {chosen}")


if __name__ == "__main__":
    main()