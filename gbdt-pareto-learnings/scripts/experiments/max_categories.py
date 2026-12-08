"""HGB with native categorical splits after the repo's "hgb" preprocessing,
varying OrdinalEncoder's max_categories (252 in the repo).

Usage: python max_categories.py DATASET [DATASET ...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

os.environ.setdefault("PIXI_ENVIRONMENT_NAME", "gbdt")
from sklbench.config import load_cases_from_script
from sklbench.runners.datasets import load_raw_data, preprocess_data

SEEDS = [0, 1, 2]
MAX_CATEGORIES = [8, 20, 40, 100, 252]
HGB_SETTINGS = {
    "default (early stopping on)": {},
    "wide": dict(max_iter=80, max_leaf_nodes=63, learning_rate=0.1),
    "small_slow": dict(max_iter=300, max_leaf_nodes=7, learning_rate=0.05),
}
BENCH_PARAMS = dict(min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False)


def raw_split(dataset, seed):
    case = next(
        c for c in load_cases_from_script("configs/gbdt_pareto.py")
        if c.data.dataset == dataset and c.implementation.library == "sklearn"
    )
    case = case.model_copy(update={"data": case.data.model_copy(update={"preprocessing_kind": None})})
    raw, desc = load_raw_data(case, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(case, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test


def cap(X_train, X_test, max_categories):
    """`HGBCategoricalCapper` from sklbench/runners/datasets/preprocessing.py,
    with `max_categories` as a parameter."""
    cats = list(X_train.select_dtypes(["category"]).columns)
    encoder = ColumnTransformer(
        [("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=-1,
            min_frequency=5, max_categories=max_categories,
        ), cats)],
        remainder="passthrough", verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    out = []
    for X in (encoder.fit_transform(X_train), encoder.transform(X_test)):
        for c in cats:
            X[c] = X[c].astype("category")
            X[c] = X[c].cat.rename_categories(X[c].cat.categories.astype("int64"))
        out.append(X)
    return out


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        splits = [raw_split(dataset, seed) for seed in SEEDS]
        X_train = splits[0][0]
        cats = list(X_train.select_dtypes(["category"]).columns)
        cards = sorted((X_train[c].nunique() for c in cats), reverse=True)
        print(f"\n=== {dataset}: {len(cats)} categorical columns, largest cardinalities {cards[:6]}", flush=True)
        capped = {k: [(*cap(Xtr, Xte, k), ytr, yte) for Xtr, Xte, ytr, yte in splits] for k in MAX_CATEGORIES}
        print(f"{'max_categories':>14s}" + "".join(f"{name:>30s}" for name in HGB_SETTINGS), flush=True)
        for k in MAX_CATEGORIES:
            cells = []
            for setting in HGB_SETTINGS.values():
                params = {**setting, **BENCH_PARAMS} if setting else {}
                aucs, t0 = [], time.perf_counter()
                for Xtr, Xte, ytr, yte in capped[k]:
                    model = HistGradientBoostingClassifier(**params).fit(Xtr, ytr)
                    aucs.append(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
                cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} ({(time.perf_counter() - t0) / len(aucs):4.1f}s)")
            print(f"{k:>14d}" + "".join(f"{c:>30s}" for c in cells), flush=True)
