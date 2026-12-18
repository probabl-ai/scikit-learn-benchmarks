"""Cost of capping HGB's leaf steps (max_delta_step) when nothing diverges:
HGB defaults trained to convergence with early stopping on the validation loss.

Usage: python multiclass_cap.py DATASET [DATASET ...]
"""
import sys
import time

from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from hgb_capped import CappedStepHGB, max_abs_leaf
from multiclass_data import DATASETS, load

SEEDS = range(5)
CAPS = [None, 100.0]

print("dataset seed cap test_logloss test_acc n_iter max_abs_leaf fit_s", flush=True)
for name in sys.argv[1:] or DATASETS:
    X, y = load(name)
    for seed in SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        for cap in CAPS:
            t0 = time.perf_counter()
            model = CappedStepHGB(
                max_delta_step=cap, max_iter=2000, learning_rate=0.1, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.0, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=20, scoring="loss",
                random_state=seed).fit(X_train, y_train)
            fit_s = time.perf_counter() - t0
            proba = model.predict_proba(X_test)
            print(f"{name} {seed} {cap} {log_loss(y_test, proba, labels=model.classes_):.5f} "
                  f"{accuracy_score(y_test, model.classes_[proba.argmax(1)]):.5f} "
                  f"{model.n_iter_} {max_abs_leaf(model):.3f} {fit_s:.1f}", flush=True)
