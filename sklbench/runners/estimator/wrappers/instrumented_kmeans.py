from __future__ import annotations

import contextlib as _contextlib
import contextvars as _contextvars
from dataclasses import dataclass as _dataclass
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
_fit_timings: _contextvars.ContextVar[_KMeansTimings | None] = _contextvars.ContextVar(
    "sklbench_kmeans_fit_timings", default=None
)


def _timed(func, field):
    def wrapper(*args, **kwargs):
        timings = _fit_timings.get()
        if timings is None:
            return func(*args, **kwargs)
        t0 = _time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            dt = _time.perf_counter() - t0
            setattr(timings, field, getattr(timings, field) + dt)

    return wrapper


def _timed_single_run(func, field):
    timed_func = _timed(func, field)

    def wrapper(*args, **kwargs):
        result = timed_func(*args, **kwargs)
        timings = _fit_timings.get()
        if timings is not None:
            timings.n_iter_total += result[-1]
        return result

    return wrapper


# Patched once, at import. Estimators fitted at the same time in several
# threads (a search with joblib's threading backend) can't each swap these
# module globals for the duration of their fit: their swaps interleave and
# leave the wrappers of other fits behind.
# Module globals are looked up at call time by `KMeans.fit` and
# `_kmeans_single_*`, so swapping them is enough. The single-run functions
# are the threadpoolctl-decorated ones, so `lloyd_time_` includes the cost
# of entering/leaving that BLAS limit context.
for _name, _field in [
    ("_kmeans_single_lloyd", "lloyd"),
    ("_kmeans_single_elkan", "elkan"),
]:
    setattr(
        _kmeans_module,
        _name,
        _timed_single_run(getattr(_kmeans_module, _name), _field),
    )
for _name, _field in [
    ("lloyd_iter_chunked_dense", "lloyd_iter"),
    ("lloyd_iter_chunked_sparse", "lloyd_iter"),
    ("_inertia_dense", "inertia"),
    ("_inertia_sparse", "inertia"),
]:
    setattr(_kmeans_module, _name, _timed(getattr(_kmeans_module, _name), _field))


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
    token = _fit_timings.set(timings)
    try:
        yield timings
    finally:
        _fit_timings.reset(token)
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
