"""XGBoost's min_child_weight with the "hgb_target" preprocessing.

Usage: python xgb_mcw.py DATASET [DATASET ...]
"""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from max_categories import SEEDS, raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

SETTINGS = {
    "wide": dict(n_estimators=80, max_leaves=63, learning_rate=0.1),
    "small_slow": dict(n_estimators=300, max_leaves=7, learning_rate=0.05),
}
MIN_CHILD_WEIGHTS = [1e-3, 0.1, 0.5, 1, 2, 5]

for dataset in sys.argv[1:]:
    data = []
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = raw_split(dataset, seed)
        X_train, X_test = PREPROCESSINGS["hgb_target"](X_train, X_test, y_train)
        data.append((X_train, X_test, y_train, y_test))
    print(f"\n=== {dataset} ({data[0][0].shape[1]} features)")
    print(f"{'min_child_weight':>16s}" + "".join(f"{s:>20s}" for s in SETTINGS), flush=True)
    for mcw in MIN_CHILD_WEIGHTS:
        cells = []
        for setting in SETTINGS.values():
            aucs = []
            for X_train, X_test, y_train, y_test in data:
                model = XGBClassifier(
                    **setting, tree_method="hist", grow_policy="lossguide", max_depth=0,
                    min_child_weight=mcw, reg_lambda=0.0, max_bin=255, enable_categorical=True,
                    n_jobs=14,
                ).fit(X_train, y_train)
                aucs.append(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
            cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f}")
        print(f"{mcw:>16g}" + "".join(f"{c:>20s}" for c in cells), flush=True)
