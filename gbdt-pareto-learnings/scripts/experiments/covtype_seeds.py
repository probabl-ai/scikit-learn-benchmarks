"""20 benchmark-like covtype fits (split seed = random_state) per variant:
how often does HGB collapse, and does LightGBM's hessian factor prevent it?"""
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from hgb_scaled import ScaledHessianHGB, lightgbm_factor, max_abs_leaf
from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

SEEDS = [int(s) for s in sys.argv[1:]] or range(20)
VARIANTS = {
    "hgb_target, p(1-p)": ("hgb_target", None),
    "hgb_target, K/(K-1)": ("hgb_target", lightgbm_factor),
    "hgb (old), p(1-p)": ("hgb", None),
}
SETTINGS = {"long_wide": 200, "longer": 500}

print("seed variant setting test_auc train_auc max_abs_leaf fit_s", flush=True)
for seed in SEEDS:
    X_train, X_test, y_train, y_test = raw_split("covtype", seed)
    prepared = {kind: PREPROCESSINGS[kind](X_train, X_test, y_train) for kind in ("hgb_target", "hgb")}
    sub = np.random.RandomState(0).choice(len(y_train), 50_000, replace=False)
    for name, (kind, factor) in VARIANTS.items():
        a, b = prepared[kind]
        for setting, n_iter in SETTINGS.items():
            t0 = time.perf_counter()
            model = ScaledHessianHGB(
                hessian_factor=factor, max_iter=n_iter, max_leaf_nodes=63, learning_rate=0.05,
                min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False,
                random_state=seed).fit(a, y_train)
            fit_s = time.perf_counter() - t0
            test_auc = roc_auc_score(y_test, model.predict_proba(b), multi_class="ovr")
            train_auc = roc_auc_score(np.asarray(y_train)[sub], model.predict_proba(a.iloc[sub]), multi_class="ovr")
            print(f"{seed} {name.replace(' ', '_')} {setting} {test_auc:.5f} {train_auc:.5f} {max_abs_leaf(model):.3f} {fit_s:.1f}", flush=True)
