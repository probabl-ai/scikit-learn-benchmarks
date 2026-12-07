"""The timing wrappers keep working when estimators are fitted in several
threads at the same time (a search with joblib's threading backend)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sklbench.runners.estimator.wrappers import (
    instrumented_hgb,
    instrumented_kmeans,
    instrumented_rf,
)

N_THREADS = 8
N_FITS = 48


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    return X, X[:, 0] + rng.normal(size=200)


def _patched_globals(module, names):
    return {name: getattr(module, name) for name in names}


@pytest.mark.parametrize(
    "make_estimator, patched_module, patched_names, check",
    [
        (
            lambda: instrumented_rf.RandomForestRegressor(n_estimators=7, n_jobs=2),
            instrumented_rf._forest_module,
            ["_parallel_build_trees"],
            lambda est: est.n_trees_built_ == 7 and est.build_trees_cpu_time_ > 0,
        ),
        (
            lambda: instrumented_hgb.HistGradientBoostingRegressor(max_iter=5),
            instrumented_hgb._hgbt_module,
            ["TreeGrower"],
            lambda est: 0 < est.grow_time_ <= est.total_time_,
        ),
        (
            lambda: instrumented_kmeans.KMeans(n_clusters=3, n_init=2),
            instrumented_kmeans._kmeans_module,
            ["_kmeans_single_lloyd", "lloyd_iter_chunked_dense", "_inertia_dense"],
            lambda est: est.n_iter_total_ >= est.n_iter_
            and 0 < est.lloyd_time_ <= est.total_time_,
        ),
    ],
    ids=["rf", "hgb", "kmeans"],
)
def test_concurrent_fits(make_estimator, patched_module, patched_names, check):
    X, y = _data()
    before = _patched_globals(patched_module, patched_names)

    with ThreadPoolExecutor(N_THREADS) as executor:
        estimators = list(
            executor.map(lambda _: make_estimator().fit(X, y), range(N_FITS))
        )

    # Each fit timed its own work, and only it.
    assert all(check(estimator) for estimator in estimators)
    # No fit left a wrapper of its own on the module.
    assert _patched_globals(patched_module, patched_names) == before
