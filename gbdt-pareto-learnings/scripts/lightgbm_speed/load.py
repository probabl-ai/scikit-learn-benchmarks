"""Loads a gbdt_pareto dataset exactly like the benchmark (hgb_target, split seed 0)."""
import os
os.environ.setdefault("PIXI_ENVIRONMENT_NAME", "gbdt")
from sklbench.config import load_cases_from_script
from sklbench.runners.datasets import load_raw_data, preprocess_data

# A checkout of the gbdt-pareto branch (configs and the hgb_target preprocessing).
W = os.environ.get("GBDT_PARETO_WORKTREE", "/home/arthur/scikit-learn-benchmarks")
CASES = {}
for c in load_cases_from_script(f"{W}/configs/gbdt_pareto.py"):
    if c.implementation.library == "sklearn":
        CASES.setdefault(c.data.dataset, c)


def load(name, seed=0):
    case = CASES[name]
    raw, desc = load_raw_data(case, random_state=seed)
    (X_train, X_test, y_train, y_test), _ = preprocess_data(case, raw, desc, random_state=seed)
    return X_train, X_test, y_train, y_test, case.metadata["task"]
