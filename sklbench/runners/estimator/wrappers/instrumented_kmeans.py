from __future__ import annotations

import contextlib as _contextlib
from dataclasses import dataclass as _dataclass
import threading as _threading
import time as _time

from sklearn.cluster import KMeans as _KMeans
from sklearn.cluster import _kmeans as _kmeans_module

__all__ = [
    "KMeans",
]


@_dataclass
class _KMeansTimings:
    init: float = 0.0
    lloyd: float = 0.0
    elkan: float = 0.0
    lloyd_iter: float = 0.0
    inertia: float = 0.0
    n_iter_total: int = 0


# Timings of the instrumented fit running in the current thread, if any. All
# the patched functions are called in the thread that called `fit`.
# A thread-local and not a ContextVar: reading a ContextVar from many threads
# gets slower with the number of threads on free-threaded Python.
_current_fit = _threading.local()

_ORIGINALS = {
    name: getattr(_kmeans_module, name)
    for name in [
        "_kmeans_single_lloyd",
        "_kmeans_single_elkan",
        "lloyd_iter_chunked_dense",
        "lloyd_iter_chunked_sparse",
        "_inertia_dense",
        "_inertia_sparse",
    ]
}


def _call_timed(name, field, args, kwargs):
    func = _ORIGINALS[name]
    timings = getattr(_current_fit, "timings", None)
    if timings is None:
        return func(*args, **kwargs)
    t0 = _time.perf_counter()
    try:
        return func(*args, **kwargs)
    finally:
        dt = _time.perf_counter() - t0
        setattr(timings, field, getattr(timings, field) + dt)


def _call_timed_single_run(name, field, args, kwargs):
    result = _call_timed(name, field, args, kwargs)
    timings = getattr(_current_fit, "timings", None)
    if timings is not None:
        timings.n_iter_total += result[-1]
    return result


# Module-level functions and not closures made by a factory: calling the same
# closure from many threads gets slower with the number of threads on
# free-threaded Python.
def _timed_kmeans_single_lloyd(*args, **kwargs):
    return _call_timed_single_run("_kmeans_single_lloyd", "lloyd", args, kwargs)


def _timed_kmeans_single_elkan(*args, **kwargs):
    return _call_timed_single_run("_kmeans_single_elkan", "elkan", args, kwargs)


def _timed_lloyd_iter_chunked_dense(*args, **kwargs):
    return _call_timed("lloyd_iter_chunked_dense", "lloyd_iter", args, kwargs)


def _timed_lloyd_iter_chunked_sparse(*args, **kwargs):
    return _call_timed("lloyd_iter_chunked_sparse", "lloyd_iter", args, kwargs)


def _timed_inertia_dense(*args, **kwargs):
    return _call_timed("_inertia_dense", "inertia", args, kwargs)


def _timed_inertia_sparse(*args, **kwargs):
    return _call_timed("_inertia_sparse", "inertia", args, kwargs)


# Patched once, at import. Estimators fitted at the same time in several
# threads (a search with joblib's threading backend) can't each swap these
# module globals for the duration of their fit: their swaps interleave and
# leave the wrappers of other fits behind.
# Module globals are looked up at call time by `KMeans.fit` and
# `_kmeans_single_*`, so swapping them is enough. The single-run functions
# are the threadpoolctl-decorated ones, so `lloyd_time_` includes the cost
# of entering/leaving that BLAS limit context.
_kmeans_module._kmeans_single_lloyd = _timed_kmeans_single_lloyd
_kmeans_module._kmeans_single_elkan = _timed_kmeans_single_elkan
_kmeans_module.lloyd_iter_chunked_dense = _timed_lloyd_iter_chunked_dense
_kmeans_module.lloyd_iter_chunked_sparse = _timed_lloyd_iter_chunked_sparse
_kmeans_module._inertia_dense = _timed_inertia_dense
_kmeans_module._inertia_sparse = _timed_inertia_sparse


@_contextlib.contextmanager
def _instrument_kmeans(estimator):
    timings = _KMeansTimings()
    original_init_centroids = estimator._init_centroids

    def timed_init_centroids(*args, **kwargs):
        t0 = _time.perf_counter()
        try:
            return original_init_centroids(*args, **kwargs)
        finally:
            timings.init += _time.perf_counter() - t0

    estimator._init_centroids = timed_init_centroids
    outer_timings = getattr(_current_fit, "timings", None)
    _current_fit.timings = timings
    try:
        yield timings
    finally:
        _current_fit.timings = outer_timings
        del estimator._init_centroids


class KMeans(_KMeans):
    def fit(self, X, y=None, sample_weight=None):
        t0 = _time.perf_counter()
        with _instrument_kmeans(self) as timings:
            result = super().fit(X, y=y, sample_weight=sample_weight)
        total = _time.perf_counter() - t0

        # Summed over all `n_init` runs. `other_time_` is input validation,
        # the `copy_x` copy, mean centering and `row_norms`.
        self.total_time_ = total
        self.init_time_ = timings.init
        self.lloyd_time_ = timings.lloyd
        self.elkan_time_ = timings.elkan
        # Lloyd only: the E+M step kernel (including the final E-step re-run
        # when convergence is not strict). The rest of `lloyd_time_` is
        # `inertia_time_` plus convergence checks and threadpoolctl overhead.
        self.lloyd_iter_time_ = timings.lloyd_iter
        self.inertia_time_ = timings.inertia
        self.other_time_ = total - timings.init - timings.lloyd - timings.elkan
        self.n_iter_total_ = timings.n_iter_total
        self.kmeans_n_threads_ = self._n_threads
        return result
