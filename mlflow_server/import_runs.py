"""Service 6 : recopie les anciens runs MLflow (dossiers mlruns/) dans le serveur mlflow-server.

Avant : chaque service avait son propre dossier mlruns/ (runs enregistrés sur Colab puis
copiés sur le PC). Après : toutes les expériences sont réunies dans UN serveur.

Usage (depuis la racine du projet, mlflow-server démarré) :
    python mlflow_server/import_runs.py llm_finetuning/mlruns audio_engine/mlruns

Pour chaque run : paramètres, tags, historique complet des métriques et petits fichiers
(images, rapports ; les fichiers de plus de 20 Mo, comme les modèles, sont ignorés).
Relancer le script ne crée pas de doublons : chaque run importé garde l'identifiant d'origine
dans le tag « imported_from ».
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

MAX_ARTIFACT_MB = 20
BATCH = 900                       # MLflow accepte au plus 1000 valeurs par appel


def import_store(src_dir: Path, dst: MlflowClient) -> tuple[int, int]:
    src = MlflowClient(tracking_uri=src_dir.resolve().as_uri())
    imported = skipped = 0
    for exp in src.search_experiments():
        runs = src.search_runs([exp.experiment_id], max_results=10000)
        if not runs:
            continue                                     # expérience vide (ex. « Default »)
        found = dst.get_experiment_by_name(exp.name)
        dst_exp_id = found.experiment_id if found else dst.create_experiment(exp.name)
        done = {r.data.tags.get("imported_from") for r in
                dst.search_runs([dst_exp_id], max_results=10000)}
        for run in runs:
            if run.info.run_id in done:
                skipped += 1
                continue
            try:
                copy_run(src, src_dir, exp.experiment_id, run, dst, dst_exp_id)
            except Exception:
                print(f"  ! échec sur {run.info.run_name} : run incomplet supprimé, relancez le script")
                raise
            imported += 1
            print(f"  + {exp.name} / {run.info.run_name}")
    return imported, skipped


def copy_run(src, src_dir, src_exp_id, run, dst, dst_exp_id) -> None:
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")
            or k in ("mlflow.runName", "mlflow.note.content", "mlflow.source.name")}
    tags["imported_from"] = run.info.run_id
    new = dst.create_run(dst_exp_id, start_time=run.info.start_time,
                         run_name=run.info.run_name, tags=tags)
    rid = new.info.run_id
    try:
        _copy_content(src, src_dir, src_exp_id, run, dst, rid)
    except Exception:
        dst.delete_run(rid)          # pas de run à moitié copié (sinon il serait ignoré ensuite)
        raise
    dst.set_terminated(rid, status=run.info.status, end_time=run.info.end_time)


def _copy_content(src, src_dir, src_exp_id, run, dst, rid) -> None:
    params = [Param(k, v) for k, v in run.data.params.items()]
    for i in range(0, len(params), 100):
        dst.log_batch(rid, params=params[i:i + 100])

    metrics = [Metric(m.key, m.value, m.timestamp, m.step)
               for key in run.data.metrics for m in src.get_metric_history(run.info.run_id, key)]
    for i in range(0, len(metrics), BATCH):
        dst.log_batch(rid, metrics=metrics[i:i + BATCH])

    # Les fichiers sont lus directement dans le dossier (le chemin enregistré pointe vers Colab)
    art_dir = src_dir / src_exp_id / run.info.run_id / "artifacts"
    if art_dir.is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            for f in art_dir.rglob("*"):
                if f.is_file() and f.stat().st_size <= MAX_ARTIFACT_MB * 1e6:
                    target = Path(tmp) / f.relative_to(art_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
            if any(Path(tmp).rglob("*")):
                dst.log_artifacts(rid, tmp)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stores", nargs="+", type=Path, help="dossiers mlruns/ à importer")
    p.add_argument("--to", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = p.parse_args()

    mlflow.set_tracking_uri(args.to)          # nécessaire pour envoyer les fichiers au serveur
    dst = MlflowClient(tracking_uri=args.to)
    for store in args.stores:
        if not store.is_dir():
            print(f"[ignoré] {store} n'existe pas")
            continue
        print(f"Import de {store} -> {args.to}")
        imported, skipped = import_store(store, dst)
        print(f"  {imported} run(s) importé(s), {skipped} déjà présent(s)")


if __name__ == "__main__":
    main()