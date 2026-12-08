"""Reproduces the HGB collapse on covtype (benchmark repeat 1: split seed 1,
random_state=1, "hgb_target" preprocessing) and tracks it tree by tree."""
import sys
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

SPLIT_SEED = 1
X_train, X_test, y_train, y_test = raw_split("covtype", SPLIT_SEED)
X_train, X_test = PREPROCESSINGS["hgb_target"](X_train, X_test, y_train)
rng = np.random.RandomState(0)
sub = rng.choice(len(X_train), 50_000, replace=False)
X_sub, y_sub = X_train.iloc[sub], np.asarray(y_train)[sub]
classes = np.unique(y_train)


def hgb(random_state, **kw):
    return HistGradientBoostingClassifier(
        max_iter=200, max_leaf_nodes=63, learning_rate=0.05, min_samples_leaf=20,
        l2_regularization=0.0, max_bins=255, early_stopping=False, random_state=random_state, **kw)


def trace(model, label):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    print(f"\n=== {label} (fit {time.perf_counter() - t0:.0f}s)", flush=True)
    leaves = [max(abs(n["value"]) for p in preds for n in p.nodes if n["is_leaf"])
              for preds in model._predictors]
    stages_sub = list(model.staged_predict_proba(X_sub))
    stages_test = list(model.staged_predict_proba(X_test))
    print(f"{'iter':>5s} {'train logloss':>14s} {'test logloss':>13s} {'test AUC':>9s} {'max |leaf|':>11s}")
    for i in list(range(9, len(stages_sub), 10)):
        print(f"{i + 1:5d} {log_loss(y_sub, stages_sub[i], labels=classes):14.4f} "
              f"{log_loss(y_test, stages_test[i], labels=classes):13.4f} "
              f"{roc_auc_score(y_test, stages_test[i], multi_class='ovr'):9.4f} {leaves[i]:11.3f}", flush=True)


which = sys.argv[1:] or ["rs1", "rs0", "lgbm"]
if "rs1" in which:
    trace(hgb(1), "HGB, random_state=1 (benchmark repeat 1)")
if "rs0" in which:
    trace(hgb(0), "HGB, random_state=0")
if "lgbm" in which:
    model = LGBMClassifier(n_estimators=200, num_leaves=63, learning_rate=0.05, min_child_samples=20,
                           reg_lambda=0.0, max_bin=255, verbosity=-1, random_state=1).fit(X_train, y_train)
    for i in (50, 100, 150, 200):
        p = model.predict_proba(X_test, num_iteration=i)
        print(f"LightGBM iter {i}: test logloss {log_loss(y_test, p, labels=classes):.4f}, "
              f"AUC {roc_auc_score(y_test, p, multi_class='ovr'):.4f}", flush=True)
