"""Native categorical splits on capped columns, plus a cross-fitted
TargetEncoder copy of every categorical column (fit on the raw values).

Usage: python cap_plus_target.py DATASET [DATASET ...]
"""
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

from max_categories import BENCH_PARAMS, HGB_SETTINGS, SEEDS, cap, raw_split


def target_encoded(X_train, X_test, y_train):
    cats = list(X_train.select_dtypes(["category"]).columns)
    encoder = TargetEncoder(target_type="binary", random_state=0)
    as_str = lambda X: X[cats].astype("object").where(X[cats].notna(), "__missing__").astype(str)
    train = encoder.fit_transform(as_str(X_train), y_train)
    test = encoder.transform(as_str(X_test))
    names = [f"{c}_target" for c in cats]
    return train, test, names


def variant(X_train, X_test, y_train, max_categories, native, target):
    cats = list(X_train.select_dtypes(["category"]).columns)
    if native:
        out_train, out_test = cap(X_train, X_test, max_categories)
    else:
        out_train, out_test = X_train.drop(columns=cats), X_test.drop(columns=cats)
    if target:
        train, test, names = target_encoded(X_train, X_test, y_train)
        out_train[names], out_test[names] = train, test
    return out_train, out_test


VARIANTS = {
    "cap 20 + target": dict(max_categories=20, native=True, target=True),
    "target only": dict(max_categories=None, native=False, target=True),
    "cap 20 only": dict(max_categories=20, native=True, target=False),
    "cap 252 + target": dict(max_categories=252, native=True, target=True),
    "cap 252 only (repo)": dict(max_categories=252, native=True, target=False),
}

for dataset in sys.argv[1:]:
    splits = [raw_split(dataset, seed) for seed in SEEDS]
    print(f"\n=== {dataset}", flush=True)
    print(f"{'variant':22s}" + "".join(f"{name:>30s}" for name in HGB_SETTINGS), flush=True)
    for name, flags in VARIANTS.items():
        prepared = [(*variant(Xtr, Xte, ytr, **flags), ytr, yte) for Xtr, Xte, ytr, yte in splits]
        cells = []
        for setting in HGB_SETTINGS.values():
            params = {**setting, **BENCH_PARAMS} if setting else {}
            aucs, t0 = [], time.perf_counter()
            for Xtr, Xte, ytr, yte in prepared:
                model = HistGradientBoostingClassifier(**params).fit(Xtr, ytr)
                aucs.append(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
            cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} ({(time.perf_counter() - t0) / len(aucs):4.1f}s)")
        print(f"{name:22s}" + "".join(f"{c:>30s}" for c in cells), flush=True)
