import sys, time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBClassifier

from data import load

N_THREADS = 14
SETTINGS = {
    "wide": dict(n=80, leaves=63, lr=0.1),
    "small_slow": dict(n=300, leaves=7, lr=0.05),
}
SEEDS = [0, 1, 2]


def cat_cols(X):
    return list(X.select_dtypes("category").columns)


def as_numeric(X):
    X = X.copy()
    for c in cat_cols(X):
        X[c] = X[c].astype("float64")
    return X


def drop_cats(X):
    return X.drop(columns=cat_cols(X))


def catboost_input(X):
    X = X.copy()
    cats = cat_cols(X)
    for c in cats:
        X[c] = X[c].astype("float64").fillna(-2).astype("int64")
    return X, cats


def hgb(s, **kw):
    params = dict(max_iter=s["n"], max_leaf_nodes=s["leaves"], learning_rate=s["lr"],
                  min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False)
    return HistGradientBoostingClassifier(**{**params, **kw})


def lgbm(s, **kw):
    params = dict(n_estimators=s["n"], num_leaves=s["leaves"], learning_rate=s["lr"],
                  min_child_samples=20, reg_lambda=0.0, max_bin=255, verbosity=-1, n_jobs=N_THREADS)
    return LGBMClassifier(**{**params, **kw})


def xgb(s, **kw):
    params = dict(n_estimators=s["n"], max_leaves=s["leaves"], learning_rate=s["lr"], tree_method="hist",
                  grow_policy="lossguide", max_depth=0, min_child_weight=1e-3, reg_lambda=0.0,
                  max_bin=255, enable_categorical=True, n_jobs=N_THREADS)
    return XGBClassifier(**{**params, **kw})


def cb(s, **kw):
    params = dict(iterations=s["n"], max_leaves=s["leaves"], learning_rate=s["lr"], grow_policy="Lossguide",
                  depth=16, min_data_in_leaf=20, max_bin=255, bootstrap_type="No", boosting_type="Plain",
                  verbose=False, allow_writing_files=False, thread_count=N_THREADS)
    return CatBoostClassifier(**{**params, **kw})


def fit_cb(model, Xtr, ytr, Xte, use_cats=True):
    if use_cats:
        Xtr, cats = catboost_input(Xtr)
        Xte, _ = catboost_input(Xte)
        model.fit(Xtr, ytr, cat_features=cats)
    else:
        model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def fit(model, Xtr, ytr, Xte):
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def target_encode(Xtr, ytr, Xte):
    cats = cat_cols(Xtr)
    enc = TargetEncoder(target_type="binary", random_state=0)
    Xtr, Xte = as_numeric(Xtr), as_numeric(Xte)
    Xtr[cats] = enc.fit_transform(Xtr[cats], ytr)
    Xte[cats] = enc.transform(Xte[cats])
    return Xtr, Xte


EXPERIMENTS = {
    # Benchmark baselines.
    "hgb": lambda s, a, b, c: fit(hgb(s), a, b, c),
    "lgbm": lambda s, a, b, c: fit(lgbm(s), a, b, c),
    "xgb": lambda s, a, b, c: fit(xgb(s), a, b, c),
    "cb": lambda s, a, b, c: fit_cb(cb(s), a, b, c),
    # CatBoost made closer to the others.
    "cb l2=0": lambda s, a, b, c: fit_cb(cb(s, l2_leaf_reg=0), a, b, c),
    "cb random_strength=0": lambda s, a, b, c: fit_cb(cb(s, random_strength=0), a, b, c),
    "cb cats as numeric": lambda s, a, b, c: fit_cb(cb(s), as_numeric(a), b, as_numeric(c), use_cats=False),
    "cb no cats": lambda s, a, b, c: fit_cb(cb(s), drop_cats(a), b, drop_cats(c), use_cats=False),
    "cb l2=0, cats as numeric": lambda s, a, b, c: fit_cb(cb(s, l2_leaf_reg=0), as_numeric(a), b, as_numeric(c), use_cats=False),
    # The others made closer to CatBoost.
    "hgb l2=3": lambda s, a, b, c: fit(hgb(s, l2_regularization=3), a, b, c),
    "hgb cats as numeric": lambda s, a, b, c: fit(hgb(s, categorical_features=None), as_numeric(a), b, as_numeric(c)),
    "hgb no cats": lambda s, a, b, c: fit(hgb(s), drop_cats(a), b, drop_cats(c)),
    "hgb target-encoded cats": lambda s, a, b, c: fit(hgb(s), *target_encode(a, b, c)[:1], b, target_encode(a, b, c)[1]),
    "lgbm cats as numeric": lambda s, a, b, c: fit(lgbm(s), as_numeric(a), b, as_numeric(c)),
    "lgbm l2=3": lambda s, a, b, c: fit(lgbm(s, reg_lambda=3), a, b, c),
    "xgb cats as numeric": lambda s, a, b, c: fit(xgb(s, enable_categorical=False), as_numeric(a), b, as_numeric(c)),
    "xgb min_child_weight=20": lambda s, a, b, c: fit(xgb(s, min_child_weight=20), a, b, c),
}

data = {seed: load(seed) for seed in SEEDS}
if __name__ != "__main__":
    EXPERIMENTS = {}
print(f"{'experiment':28s}" + "".join(f"{s:>22s}" for s in SETTINGS), flush=True)
for name, run in EXPERIMENTS.items():
    cells = []
    for s_name, s in SETTINGS.items():
        aucs, t0 = [], time.perf_counter()
        for seed, (Xtr, Xte, ytr, yte) in data.items():
            aucs.append(roc_auc_score(yte, run(s, Xtr, ytr, Xte)))
        cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} {time.perf_counter() - t0:4.0f}s")
    print(f"{name:28s}" + "".join(f"{c:>22s}" for c in cells), flush=True)
