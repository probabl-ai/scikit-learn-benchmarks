"""Does capping HGB's leaf steps (max_delta_step) prevent the covtype collapse?
Benchmark-like fits: split seed = random_state, learning rate 0.05, 63 leaves,
500 trees, scored after 200 and 500 trees.

Usage: python covtype_cap.py SEED[:PREPROCESSING_KIND] ...
"""
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from hgb_capped import CappedStepHGB, max_abs_leaf
from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

CAPS = [100.0]  # uncapped fits: covtype_seeds.py (identical models)
PREPROCESSING_KINDS = ["hgb", "hgb_target"]

print("seed preprocessing cap auc_200 auc_500 train_auc_500 max_abs_leaf fit_s", flush=True)
for arg in sys.argv[1:]:
    seed, _, only_kind = arg.partition(":")
    seed = int(seed)
    X_train, X_test, y_train, y_test = raw_split("covtype", seed)
    sub = np.random.RandomState(0).choice(len(y_train), 50_000, replace=False)
    for kind in [only_kind] if only_kind else PREPROCESSING_KINDS:
        a, b = PREPROCESSINGS[kind](X_train, X_test, y_train)
        for cap in CAPS:
            t0 = time.perf_counter()
            model = CappedStepHGB(
                max_delta_step=cap, max_iter=500, max_leaf_nodes=63, learning_rate=0.05,
                min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False,
                random_state=seed).fit(a, y_train)
            fit_s = time.perf_counter() - t0
            aucs = {}
            for i, proba in enumerate(model.staged_predict_proba(b), start=1):
                if i in (200, 500):
                    aucs[i] = roc_auc_score(y_test, proba, multi_class="ovr")
            train_auc = roc_auc_score(np.asarray(y_train)[sub], model.predict_proba(a.iloc[sub]), multi_class="ovr")
            print(f"{seed} {kind} {cap} {aucs[200]:.5f} {aucs[500]:.5f} {train_auc:.5f} "
                  f"{max_abs_leaf(model):.3f} {fit_s:.1f}", flush=True)
