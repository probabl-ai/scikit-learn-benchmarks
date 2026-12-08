"""Loads kddcup09_churn exactly like the gbdt_pareto benchmark (same loader,
"hgb" preprocessing, split seed = repeat index)."""
import os

os.environ.setdefault("PIXI_ENVIRONMENT_NAME", "gbdt")
from sklbench.config import load_cases_from_script
from sklbench.runners.datasets import load_raw_data, preprocess_data

CASE = next(
    c for c in load_cases_from_script("configs/gbdt_pareto.py")
    if c.data.dataset == "kddcup09_churn" and c.implementation.library == "sklearn"
)


def load(seed):
    raw, desc = load_raw_data(CASE, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(CASE, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test
