"""HGB with p(1-p) vs K/(K-1) * p(1-p) multiclass hessians, each trained to
convergence with early stopping on the validation loss."""
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from hgb_scaled import ScaledHessianHGB, lightgbm_factor, max_abs_leaf
from multiclass_data import DATASETS, load

SEEDS = range(5)
FACTORS = {"p(1-p)": None, "K/(K-1)": lightgbm_factor}

print("dataset seed hessian test_logloss test_acc test_auc n_iter max_abs_leaf fit_s", flush=True)
for name in sys.argv[1:] or DATASETS:
    X, y = load(name)
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        for f_name, factor in FACTORS.items():
            t0 = time.perf_counter()
            model = ScaledHessianHGB(
                hessian_factor=factor, max_iter=2000, learning_rate=0.1, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.0, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=20, scoring="loss",
                random_state=seed).fit(X_train, y_train)
            fit_s = time.perf_counter() - t0
            proba = model.predict_proba(X_test)
            print(f"{name} {seed} {f_name} {log_loss(y_test, proba, labels=model.classes_):.5f} "
                  f"{accuracy_score(y_test, model.classes_[proba.argmax(1)]):.5f} "
                  f"{roc_auc_score(y_test, proba, multi_class='ovr', labels=model.classes_):.5f} "
                  f"{model.n_iter_} {max_abs_leaf(model):.3f} {fit_s:.1f}", flush=True)
