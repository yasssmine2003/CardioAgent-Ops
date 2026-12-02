"""Tests de la validation croisée (sans dataset : données synthétiques)."""
import numpy as np
import pandas as pd
import pytest

from src.cross_validation import (assign_folds, check_folds, fold_metrics, recall_at_specificity,
                                  summarize)


def fake_meta(n_recordings=60, segments=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_recordings):
        source = "pascal_B" if r % 3 == 0 else "physionet2016"
        group = f"p{r // 2}" if source == "pascal_B" else f"rec{r}"      # patients PASCAL : 2 audios
        label = int(rng.random() < 0.3)
        rows += [{"path": f"a{r}.wav", "group_id": group, "source": source, "label": label}
                 for _ in range(segments)]
    return pd.DataFrame(rows)


def test_folds_cover_everything_without_leakage():
    meta = fake_meta()
    folds = assign_folds(meta, n_folds=5)
    assert set(folds) == {0, 1, 2, 3, 4}
    check_folds(meta, folds)                                      # ne lève pas d'erreur
    # tous les segments d'un même audio sont dans le même fold
    assert (pd.DataFrame({"p": meta["path"], "f": folds}).groupby("p")["f"].nunique() == 1).all()


def test_folds_are_reproducible():
    meta = fake_meta()
    assert (assign_folds(meta) == assign_folds(meta)).all()


def test_check_folds_detects_a_shared_patient():
    meta = fake_meta()
    folds = assign_folds(meta)
    patient_rows = meta.index[meta["group_id"] == "p0"]            # 2 audios du même patient
    folds[patient_rows[0]] = (folds[patient_rows[0]] + 1) % 5
    with pytest.raises(ValueError, match="Fuite"):
        check_folds(meta, folds)


def test_recall_at_specificity():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    perfect = np.array([.1, .2, .3, .4, .45, .6, .7, .8, .9, .95])
    assert recall_at_specificity(y, perfect, 0.8) == 1.0
    reversed_ = 1 - perfect
    assert recall_at_specificity(y, reversed_, 0.8) == 0.0


def test_fold_metrics_and_summary():
    meta = fake_meta()
    rng = np.random.default_rng(1)
    proba = np.clip(meta["label"] * 0.6 + rng.random(len(meta)) * 0.5, 0, 1)
    m = fold_metrics(meta["label"].to_numpy(), proba, meta)
    assert set(m) == {"auc", "recall_at_spec70", "recall_at_spec80", "rec_auc", "rec_recall_at_spec80"}
    assert 0.5 < m["auc"] <= 1
    results = pd.DataFrame([{"model": "a", "fold": f, **m} for f in range(3)] +
                           [{"model": "b", "fold": f, **{k: v / 2 for k, v in m.items()}} for f in range(3)])
    summary = summarize(results)
    assert list(summary["model"]) == ["a", "b"]                   # trié par AUC moyenne
    assert summary.loc[0, "auc_std"] == 0


def test_choose_k_keeps_smallest_converged_k():
    from src.cross_validation import choose_k
    stats = pd.DataFrame({"k": [3, 5, 7, 10], "auc_mean": [0.940, 0.957, 0.959, 0.960]})
    assert choose_k(stats, tolerance=0.005) == 5          # 0.957 est à 0.003 de 0.960
    assert choose_k(stats, tolerance=0.0005) == 10        # seul k = 10 est assez proche de lui-même


def test_assign_folds_accepts_any_k():
    meta = fake_meta(n_recordings=80)
    for k in (3, 7, 10):
        folds = assign_folds(meta, n_folds=k)
        assert set(folds) == set(range(k))
        check_folds(meta, folds)