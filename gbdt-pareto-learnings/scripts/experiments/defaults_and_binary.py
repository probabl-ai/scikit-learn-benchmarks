"""1. shuttle with each library's defaults (only threads set to 1).
2. HGB defaults with and without a step cap on binary datasets.
Runs tasks in parallel single-thread processes (spawned, so OMP settings
apply before any OpenMP runtime starts).

Usage: python defaults_and_binary.py N_PROCESSES [PREVIOUS_LOG]
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("GOMP_SPINCOUNT", "300000")

import multiprocessing as mp

SEEDS = range(5)
SHUTTLE_VARIANTS = ["hgb", "hgb_cap100", "lightgbm", "xgboost", "catboost"]
BINARY_DATASETS = ["fraud", "kddcup09_churn", "bank_marketing", "kick", "amazon_employee_access"]


def binary_split(dataset, seed):
    from sklbench.config import load_cases_from_script
    from sklbench.runners.datasets import load_raw_data, preprocess_data

    os.environ.setdefault("PIXI_ENVIRONMENT_NAME", "gbdt")
    case = next(c for c in load_cases_from_script("configs/gbdt_pareto.py")
                if c.implementation.library == "sklearn")
    case = case.model_copy(update={"data": case.data.model_copy(
        update={"dataset": dataset, "preprocessing_kind": "hgb"})})
    raw, desc = load_raw_data(case, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(case, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test


def run(task):
    import time
    import warnings

    import numpy as np
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split

    from hgb_capped import CappedStepHGB, max_abs_leaf

    warnings.filterwarnings("ignore")
    experiment, dataset, seed, variant = task
    t0 = time.perf_counter()
    if experiment == "shuttle":
        from multiclass_data import load

        X, y = load("shuttle")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        if variant.startswith("hgb"):
            model = CappedStepHGB(max_delta_step=100.0 if variant == "hgb_cap100" else None, random_state=seed)
        elif variant == "lightgbm":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(n_jobs=1, random_state=seed, verbosity=-1)
        elif variant == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier(n_jobs=1, random_state=seed)
        else:
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(thread_count=1, random_seed=seed, verbose=False, allow_writing_files=False)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        classes = np.unique(y_train)
        extra = (f"n_iter={model.n_iter_} max_abs_leaf={max_abs_leaf(model):.2f}"
                 if variant.startswith("hgb") else "")
        return (f"shuttle seed={seed} {variant} test_logloss={log_loss(y_test, proba, labels=classes):.5f} "
                f"test_acc={accuracy_score(y_test, classes[proba.argmax(1)]):.5f} {extra} fit={time.perf_counter() - t0:.0f}s")
    X_train, X_test, y_train, y_test = binary_split(dataset, seed)
    model = CappedStepHGB(max_delta_step=100.0 if variant == "cap100" else None, random_state=seed).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return (f"binary {dataset} seed={seed} {variant} test_logloss={log_loss(y_test, proba):.5f} "
            f"test_auc={roc_auc_score(y_test, proba):.5f} n_iter={model.n_iter_} "
            f"max_abs_leaf={max_abs_leaf(model):.3f} fit={time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    tasks = [("shuttle", "shuttle", s, v) for v in SHUTTLE_VARIANTS for s in SEEDS]
    tasks += [("binary", d, s, v) for d in BINARY_DATASETS for s in SEEDS for v in ("none", "cap100")]
    if len(sys.argv) > 2:
        # Skip the tasks already in a previous log.
        done = open(sys.argv[2]).read()
        tasks = [t for t in tasks if (
            f"shuttle seed={t[2]} {t[3]} " if t[0] == "shuttle" else f"binary {t[1]} seed={t[2]} {t[3]} ") not in done]
        print(f"# {len(tasks)} tasks left", flush=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for line in pool.imap_unordered(run, tasks):
            print(line, flush=True)
