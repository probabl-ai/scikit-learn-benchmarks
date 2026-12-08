"""Does a small l2_regularization prevent HGB's divergence, and what does it
cost when nothing diverges? The l2=0 baselines come from earlier runs with
identical fits. Parallel single-thread processes.

Usage: python l2_study.py N_PROCESSES
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("GOMP_SPINCOUNT", "300000")

import multiprocessing as mp

L2S = [0.1, 1.0]
SEEDS = range(5)
BINARY = ["fraud", "kddcup09_churn", "bank_marketing", "kick", "amazon_employee_access"]
MULTICLASS = ["letter", "satimage", "pendigits", "connect-4"]
# Covtype fits that diverged without L2 (seed, preprocessing), then stable controls.
COVTYPE = [(1, "hgb_target"), (1, "hgb"), (2, "hgb"), (5, "hgb"), (5, "hgb_target"), (8, "hgb"),
           (9, "hgb"), (10, "hgb_target"), (14, "hgb"), (14, "hgb_target"),
           (0, "hgb"), (0, "hgb_target"), (7, "hgb")]


def run(task):
    import time
    import warnings

    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split

    from hgb_capped import max_abs_leaf

    warnings.filterwarnings("ignore")
    kind, dataset, seed, l2, prep = task
    t0 = time.perf_counter()
    leaf = lambda m: f"max_abs_leaf={max_abs_leaf(m):.2f}"
    if kind in ("shuttle", "multiclass"):
        from multiclass_data import load

        X, y = load(dataset)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        params = dict(random_state=seed, l2_regularization=l2)
        if kind == "multiclass":
            params |= dict(max_iter=2000, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                           early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, scoring="loss")
        model = HistGradientBoostingClassifier(**params).fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        return (f"{kind} {dataset} seed={seed} l2={l2} test_logloss={log_loss(y_test, proba, labels=model.classes_):.5f} "
                f"test_acc={accuracy_score(y_test, model.classes_[proba.argmax(1)]):.5f} n_iter={model.n_iter_} {leaf(model)} "
                f"fit={time.perf_counter() - t0:.0f}s")
    from defaults_and_binary import binary_split
    if kind == "binary":
        X_train, X_test, y_train, y_test = binary_split(dataset, seed)
        model = HistGradientBoostingClassifier(random_state=seed, l2_regularization=l2).fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        return (f"binary {dataset} seed={seed} l2={l2} test_logloss={log_loss(y_test, proba):.5f} "
                f"test_auc={roc_auc_score(y_test, proba):.5f} n_iter={model.n_iter_} {leaf(model)} "
                f"fit={time.perf_counter() - t0:.0f}s")
    from max_categories import raw_split
    from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

    X_train, X_test, y_train, y_test = raw_split("covtype", seed)
    a, b = PREPROCESSINGS[prep](X_train, X_test, y_train)
    model = HistGradientBoostingClassifier(
        max_iter=500, max_leaf_nodes=63, learning_rate=0.05, min_samples_leaf=20, l2_regularization=l2,
        max_bins=255, early_stopping=False, random_state=seed).fit(a, y_train)
    aucs = {i: roc_auc_score(y_test, p, multi_class="ovr")
            for i, p in enumerate(model.staged_predict_proba(b), start=1) if i in (200, 500)}
    return (f"covtype {prep} seed={seed} l2={l2} auc_200={aucs[200]:.5f} auc_500={aucs[500]:.5f} {leaf(model)} "
            f"fit={time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    tasks = [("covtype", "covtype", s, l2, p) for s, p in COVTYPE for l2 in L2S]
    tasks += [("shuttle", "shuttle", s, l2, None) for s in SEEDS for l2 in L2S]
    tasks += [("binary", d, s, l2, None) for d in BINARY for s in SEEDS for l2 in L2S]
    tasks += [("multiclass", d, s, l2, None) for d in MULTICLASS for s in SEEDS for l2 in L2S]
    print(f"# {len(tasks)} tasks", flush=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for line in pool.imap_unordered(run, tasks):
            print(line, flush=True)
