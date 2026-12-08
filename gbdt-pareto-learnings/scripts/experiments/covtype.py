"""Why does HGB lose ROC AUC on covtype with the "hgb_target" preprocessing,
but not LightGBM? Same splits and settings as the gbdt_pareto benchmark."""
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import (
    CappedCategoricalsWithTargetEncoding,
    HGBCategoricalCapper,
)

SEEDS = [0, 1]
SETTINGS = {
    "long_wide": dict(n=200, leaves=63, lr=0.05),
    "longer": dict(n=500, leaves=63, lr=0.05),
}


def native(cap):
    def prep(Xtr, Xte, ytr):
        capper = HGBCategoricalCapper(max_categories=cap).fit(Xtr)
        return capper.transform(Xtr), capper.transform(Xte)
    return prep


def native_and_target(cap, keep_native=True, plain=False):
    def prep(Xtr, Xte, ytr):
        enc = CappedCategoricalsWithTargetEncoding(max_categories=cap, target_type="multiclass")
        a, b = enc.fit_transform(Xtr, ytr), enc.transform(Xte)
        cats = enc.capper_.categorical_columns_
        if not keep_native:
            a, b = a.drop(columns=cats), b.drop(columns=cats)
        return a, b
    return prep


def plain_numbers(Xtr, Xte, ytr):
    capper = HGBCategoricalCapper(max_categories=None, min_frequency=None).fit(Xtr)
    a, b = capper.transform(Xtr), capper.transform(Xte)
    for c in capper.categorical_columns_:
        a[c], b[c] = a[c].astype("float64"), b[c].astype("float64")
    return a, b


VARIANTS = {
    "A cap 252, native (old)": native(252),
    "B cap 20 + target (new)": native_and_target(20),
    "C cap 252 + target": native_and_target(252),
    "D cap 20, native": native(20),
    "E target only": native_and_target(20, keep_native=False),
    "F plain numbers": plain_numbers,
}
MODELS = {
    "hgb": lambda s: HistGradientBoostingClassifier(
        max_iter=s["n"], max_leaf_nodes=s["leaves"], learning_rate=s["lr"], min_samples_leaf=20,
        l2_regularization=0.0, max_bins=255, early_stopping=False),
    "lgbm": lambda s: LGBMClassifier(
        n_estimators=s["n"], num_leaves=s["leaves"], learning_rate=s["lr"], min_child_samples=20,
        reg_lambda=0.0, max_bin=255, verbosity=-1),
}

if __name__ == "__main__":
    splits = [raw_split("covtype", seed) for seed in SEEDS]
    Xtr = splits[0][0]
    cats = list(Xtr.select_dtypes("category").columns)
    print("covtype categorical columns:", {c: Xtr[c].nunique() for c in cats}, flush=True)
    prepared = {}
    for name, prep in VARIANTS.items():
        prepared[name] = [(*prep(a, b, c), c, d) for a, b, c, d in splits]
        a = prepared[name][0][0]
        print(f"  {name}: {a.shape[1]} features", flush=True)
    print(f"\n{'model':5s} {'variant':26s}" + "".join(f"{s:>28s}" for s in SETTINGS), flush=True)
    for model_name, make in MODELS.items():
        for name, data in prepared.items():
            cells = []
            for s in SETTINGS.values():
                aucs, t0 = [], time.perf_counter()
                for a, b, ytr, yte in data:
                    proba = make(s).fit(a, ytr).predict_proba(b)
                    aucs.append(roc_auc_score(yte, proba, multi_class="ovr"))
                cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} ({(time.perf_counter() - t0) / len(aucs):4.0f}s)")
            print(f"{model_name:5s} {name:26s}" + "".join(f"{c:>28s}" for c in cells), flush=True)
