"""skore's baseline (skrub.tabular_pipeline) vs TargetEncoder variants on any
gbdt_pareto classification dataset, on the benchmark's splits.

Usage: python skrub_target_any.py DATASET
"""
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from skrub import TableVectorizer, ToCategorical, tabular_pipeline

os.environ.setdefault("PIXI_ENVIRONMENT_NAME", "gbdt")
from sklbench.config import load_cases_from_script
from sklbench.runners.datasets import load_raw_data, preprocess_data

DATASET = sys.argv[1]
SEEDS = [0, 1, 2]
HGB_SETTINGS = {
    "default (early stopping on)": {},
    "wide": dict(max_iter=80, max_leaf_nodes=63, learning_rate=0.1),
    "small_slow": dict(max_iter=300, max_leaf_nodes=7, learning_rate=0.05),
}
BENCH_PARAMS = dict(min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False)

CASE = next(
    c for c in load_cases_from_script("configs/gbdt_pareto.py")
    if c.data.dataset == DATASET and c.implementation.library == "sklearn"
)
RAW_CASE = CASE.model_copy(update={"data": CASE.data.model_copy(update={"preprocessing_kind": None})})


def split(case, seed):
    raw, desc = load_raw_data(case, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(case, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test


def score(make_model, datasets):
    aucs, t0 = [], time.perf_counter()
    for X_train, X_test, y_train, y_test in datasets:
        model = make_model().fit(X_train, y_train)
        aucs.append(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    return f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f} ({(time.perf_counter() - t0) / len(aucs):5.1f}s/fit)"


def target_encoder():
    return TargetEncoder(target_type="binary", random_state=0)


def vectorized(hgb, low_cardinality):
    vectorizer = TableVectorizer(low_cardinality=low_cardinality, high_cardinality=target_encoder())
    return make_pipeline(vectorizer, hgb)


raw = [split(RAW_CASE, seed) for seed in SEEDS]
prepped = [split(CASE, seed) for seed in SEEDS]
X_train = raw[0][0]
cats = list(X_train.select_dtypes(["category", "object", "string"]).columns)
cards = sorted((X_train[c].nunique() for c in cats), reverse=True)
print(f"{DATASET}: raw train {X_train.shape}, {len(cats)} categorical columns, "
      f"{sum(n > 40 for n in cards)} with > 40 values, largest cardinalities {cards[:5]}, "
      f"GOMP_SPINCOUNT={os.environ.get('GOMP_SPINCOUNT')}")
for name, setting in HGB_SETTINGS.items():
    params = {**setting, **BENCH_PARAMS} if setting else {}
    print(f"\n{name}:")
    print("  native, benchmark preprocessing (252 cap) ", score(lambda: HistGradientBoostingClassifier(**params), prepped))
    print("  <= 40 native, > 40 StringEncoder (skore)  ", score(lambda: tabular_pipeline(HistGradientBoostingClassifier(**params)), raw))
    print("  <= 40 native, > 40 TargetEncoder          ", score(lambda: vectorized(HistGradientBoostingClassifier(**params), ToCategorical()), raw))
    print("  all TargetEncoder                         ", score(lambda: vectorized(HistGradientBoostingClassifier(**params), target_encoder()), raw))
