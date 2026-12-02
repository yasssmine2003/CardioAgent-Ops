"""Validation croisée en k folds des 5 modèles (réglages retenus), avec suivi MLflow.

Usage (depuis audio_engine/, GPU recommandé : Colab) :
    python -m scripts.cross_validate                       # les 5 modèles, k = 5
    python -m scripts.cross_validate --k 7                 # k choisi par scripts/choose_k.py
    python -m scripts.cross_validate --models cnn svm      # une partie seulement

Sorties :
    data/reports/cross_validation_folds.csv     un score par modèle et par fold
    data/reports/cross_validation_summary.csv   moyenne ± écart-type par modèle
    MLflow : run « cross_validation » (+ un run enfant par modèle, figure des scores par fold)
"""
from __future__ import annotations

import argparse
import logging
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from src import config
from src.cross_validation import (BEST_CONFIGS, N_FOLDS, assign_folds, check_folds, fold_metrics,
                                  summarize)
from src.feature_loader import load_1d, load_mel
from src.mlflow_tracking import log_figure, setup_mlflow
from src.models import CLASSICAL_MODELS, DEEP_MODELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
logging.getLogger("mlflow").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)
ALL_MODELS = list(CLASSICAL_MODELS) + list(DEEP_MODELS)


def pooled(loader) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Train + validation réunis (le test n'est jamais chargé)."""
    parts = [loader(split) for split in ("train", "val")]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    meta = pd.concat([p[2] for p in parts], ignore_index=True)
    return X, y, meta


def load_pool(models: list[str]) -> dict:
    """Données communes : vecteurs 1D, Mel (seulement si un réseau est demandé), labels, métadonnées."""
    X1, y, meta = pooled(load_1d)
    Xmel = pooled(load_mel)[0] if any(m in DEEP_MODELS for m in models) else None
    return {"X1": X1, "Xmel": Xmel, "y": y, "meta": meta}


def fit_predict_classical(name: str, X_tr, y_tr, X_te) -> np.ndarray:
    model = CLASSICAL_MODELS[name].build_model(**{k: v for k, v in BEST_CONFIGS[name].items()})
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def fit_predict_deep(name: str, X_tr, y_tr, X_te) -> np.ndarray:
    """Même entraînement qu'à l'étape 4, pendant un nombre d'époques fixe."""
    import torch
    from torch import nn

    from src.models.common import NormalizedModel
    from src.training.train_deep import DEVICE, predict_proba, set_seed, train_one_epoch

    params = BEST_CONFIGS[name]
    set_seed()
    Xtr = torch.from_numpy(X_tr).to(DEVICE)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE)
    norm = (Xtr.mean().item(), Xtr.std().item())           # calculés sur la partie entraînement du fold
    model = NormalizedModel(DEEP_MODELS[name].build_model(**params), *norm).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=params["learning_rate"], weight_decay=config.WEIGHT_DECAY)
    n_pos = float(y_tr.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y_tr) - n_pos) / n_pos, device=DEVICE))
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    for _ in range(params["epochs"]):
        train_one_epoch(model, Xtr, ytr, optimizer, loss_fn, generator)
    proba = predict_proba(model, torch.from_numpy(X_te).to(DEVICE))
    del model, Xtr, ytr
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return proba


def run_cv(name: str, k: int, data: dict, log_to_mlflow: bool = True) -> list[dict]:
    """k entraînements d'un modèle ; renvoie une ligne de métriques par fold."""
    meta, y = data["meta"], data["y"]
    folds = assign_folds(meta, n_folds=k)
    check_folds(meta, folds)
    X = data["X1"] if name in CLASSICAL_MODELS else data["Xmel"]
    rows = []
    for f in range(k):
        tr, te = folds != f, folds == f
        start = time.perf_counter()
        if name in CLASSICAL_MODELS:
            proba = fit_predict_classical(name, X[tr], y[tr], X[te])
        else:
            proba = fit_predict_deep(name, X[tr], y[tr], X[te])
        m = fold_metrics(y[te], proba, meta[te].reset_index(drop=True))
        m["train_time_s"] = time.perf_counter() - start
        if log_to_mlflow:
            mlflow.log_metrics({f"fold_{key}": v for key, v in m.items()}, step=f)
        rows.append({"model": name, "k": k, "fold": f, **m})
        logger.info("%s k=%d fold %d : AUC=%.3f, AUC enregistrement=%.3f, Recall@spé80=%.3f",
                    name, k, f, m["auc"], m["rec_auc"], m["recall_at_spec80"])
    return rows


def plot_folds(results: pd.DataFrame, k: int) -> plt.Figure:
    """AUC de chaque fold (points) et moyenne (barre) pour chaque modèle."""
    order = results.groupby("model")["auc"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, name in enumerate(order):
        scores = results.loc[results["model"] == name, "auc"]
        ax.bar(i, scores.mean(), color="#cfd8e3", width=0.6)
        ax.errorbar(i, scores.mean(), yerr=scores.std(), color="black", capsize=4)
        ax.scatter(np.full(len(scores), i), scores, color="#1f5fa8", zorder=3)
    ax.set(xticks=range(len(order)), xticklabels=order, ylabel="AUC (segments)",
           ylim=(max(0.0, results["auc"].min() - 0.05), 1.0),
           title=f"Validation croisée ({k} folds) : AUC par fold, moyenne ± écart-type")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--k", type=int, default=N_FOLDS, help="nombre de folds (voir scripts/choose_k.py)")
    args = parser.parse_args()

    data = load_pool(args.models)
    folds = assign_folds(data["meta"], n_folds=args.k)
    for f in range(args.k):
        part = data["meta"][folds == f]
        logger.info("Fold %d : %d enregistrements, %d segments, %.1f %% pathologiques",
                    f, part["path"].nunique(), len(part), 100 * part["label"].mean())

    setup_mlflow()
    rows = []
    with mlflow.start_run(run_name="cross_validation"):
        mlflow.set_tags({"stage": "cross_validation", "family": "evaluation"})
        mlflow.log_params({"n_folds": args.k, "pool": "train+val", "split": "StratifiedGroupKFold",
                           "group": "group_id", "strata": "source x label", "seed": config.RANDOM_SEED})
        for name in args.models:
            with mlflow.start_run(run_name=f"cv {name}", nested=True):
                mlflow.log_params(BEST_CONFIGS[name])
                model_rows = run_cv(name, args.k, data)
                res = pd.DataFrame(model_rows)
                mlflow.log_metrics({f"cv_{m}_{s}": getattr(res[m], s)() for m in
                                    ("auc", "rec_auc", "recall_at_spec70", "recall_at_spec80")
                                    for s in ("mean", "std")})
                rows += model_rows

        results = pd.DataFrame(rows)
        summary = summarize(results.drop(columns="k"))
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(config.REPORTS_DIR / "cross_validation_folds.csv", index=False)
        summary.to_csv(config.REPORTS_DIR / "cross_validation_summary.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "cross_validation_summary.csv"))
        log_figure(plot_folds(results, args.k), "cross_validation_auc.png")

    cols = ["model", "auc_mean", "auc_std", "rec_auc_mean", "rec_auc_std",
            "recall_at_spec80_mean", "recall_at_spec80_std"]
    print(f"\n=== Validation croisée ({args.k} folds, train + validation) ===")
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()