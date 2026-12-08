"""skore's HGB baseline (skrub.tabular_pipeline) on kddcup09_churn, on the
benchmark's splits but without its "hgb" preprocessing (no 252-category cap)."""
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from skrub import tabular_pipeline

from data import CASE, load
from sklbench.runners.datasets import load_raw_data, preprocess_data

SEEDS = [0, 1, 2]
SETTINGS = {
    "wide": dict(max_iter=80, max_leaf_nodes=63, learning_rate=0.1),
    "small_slow": dict(max_iter=300, max_leaf_nodes=7, learning_rate=0.05),
}
BENCH_PARAMS = dict(min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False)
RAW_CASE = CASE.model_copy(update={"data": CASE.data.model_copy(update={"preprocessing_kind": None})})


def load_raw(seed):
    raw, desc = load_raw_data(RAW_CASE, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(RAW_CASE, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test


def score(make_model, datasets):
    aucs, t0 = [], time.perf_counter()
    for X_train, X_test, y_train, y_test in datasets:
        model = make_model().fit(X_train, y_train)
        aucs.append(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    return f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} ({(time.perf_counter() - t0) / len(aucs):.1f}s/fit)"


def main():
    print("GOMP_SPINCOUNT =", os.environ.get("GOMP_SPINCOUNT"))
    raw = [load_raw(seed) for seed in SEEDS]
    X_train = raw[0][0]
    cats = list(X_train.select_dtypes(["category", "object", "string"]).columns)
    print(f"raw train: {X_train.shape}, {len(cats)} categorical columns, "
          f"{sum(X_train[c].nunique() > 40 for c in cats)} with > 40 values")
    prepped = [load(seed) for seed in SEEDS]

    print("\nskore baseline, default HGB (early stopping on):")
    print("  tabular_pipeline, raw data        ", score(lambda: tabular_pipeline(HistGradientBoostingClassifier()), raw))
    print("  plain HGB, benchmark preprocessing", score(lambda: HistGradientBoostingClassifier(), prepped))
    for name, setting in SETTINGS.items():
        print(f"\n{name} (benchmark settings, no early stopping):")
        print("  tabular_pipeline, raw data        ", score(
            lambda: tabular_pipeline(HistGradientBoostingClassifier(**setting, **BENCH_PARAMS)), raw))
        print("  plain HGB, benchmark preprocessing", score(
            lambda: HistGradientBoostingClassifier(**setting, **BENCH_PARAMS), prepped))


if __name__ == "__main__":
    main()
