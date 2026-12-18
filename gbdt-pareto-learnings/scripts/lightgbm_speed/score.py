import os, sys
import numpy as np
from load import load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
X, X_test, y, y_test, _ = load("covtype")
for rw, ub in (("0", "0"), ("1", "1"), ("sparse", "1")):
    os.environ["SKLEARN_HGB_ROWWISE"], os.environ["SKLEARN_HGB_USED_BINS"] = rw, ub
    est = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=63, learning_rate=0.1, min_samples_leaf=20,
                                         l2_regularization=0.1, early_stopping=False, random_state=0).fit(X, y)
    p = est.predict_proba(X_test)
    n_diff_trees = None
    print(f"rowwise={rw:6s} acc {accuracy_score(y_test, p.argmax(1)):.5f} log loss {log_loss(y_test, p):.5f}", flush=True)
