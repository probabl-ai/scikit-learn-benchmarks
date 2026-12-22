"""Public multiclass datasets from OpenML, cached in the scratchpad."""
import os

import numpy as np
from sklearn.datasets import fetch_openml

DATA_HOME = os.path.join(os.path.dirname(__file__), "..", "openml")
DATASETS = {"letter": 6, "satimage": 182, "pendigits": 32, "connect-4": 40668, "shuttle": 40685}


def load(name):
    bunch = fetch_openml(data_id=DATASETS[name], as_frame=True, data_home=DATA_HOME, parser="auto")
    X = bunch.data.copy()
    cats = X.select_dtypes(["category", "object"]).columns
    X[cats] = X[cats].astype("category")
    y = bunch.target.astype("category").cat.codes.to_numpy()
    return X, y


if __name__ == "__main__":
    for name in DATASETS:
        X, y = load(name)
        freq = np.bincount(y) / len(y)
        print(f"{name:10s} {X.shape} {len(freq)} classes, categorical columns: "
              f"{len(X.select_dtypes('category').columns)}, smallest class {freq.min():.4%}")
