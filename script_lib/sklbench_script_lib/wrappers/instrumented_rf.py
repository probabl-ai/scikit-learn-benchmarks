from __future__ import annotations

import time as _time

from sklearn.ensemble import (
    RandomForestClassifier as _RandomForestClassifier,
    RandomForestRegressor as _RandomForestRegressor,
)
from sklearn.ensemble import _forest as _forest_module

__all__ = [
    "RandomForestClassifier",
    "RandomForestRegressor",
]


_INTERVAL_ATTRIBUTE = "_sklbench_fit_interval"
_original_parallel_build_trees = _forest_module._parallel_build_trees


def _timed_parallel_build_trees(*args, **kwargs):
    tree = args[0] if args else kwargs["tree"]
    # The trees of an instrumented forest are marked during its fit.
    if not hasattr(tree, _INTERVAL_ATTRIBUTE):
        return _original_parallel_build_trees(*args, **kwargs)
    t0 = _time.perf_counter()
    try:
        return _original_parallel_build_trees(*args, **kwargs)
    finally:
        # Stored on the tree, not appended to a list of the forest: an object
        # written by all the worker threads is a contention point at high
        # thread counts on free-threaded Python, in the thread scaling this
        # wrapper measures.
        setattr(tree, _INTERVAL_ATTRIBUTE, (t0, _time.perf_counter()))


# Patched once, at import. Forests fitted at the same time in several threads
# (a search with joblib's threading backend) can't each swap this module
# global for the duration of their fit: their swaps interleave and leave the
# wrappers of other fits behind.
_forest_module._parallel_build_trees = _timed_parallel_build_trees


class _InstrumentedForestMixin:
    _sklbench_fitting = False

    def _make_estimator(self, append=True, random_state=None):
        tree = super()._make_estimator(append=append, random_state=random_state)
        if self._sklbench_fitting:
            setattr(tree, _INTERVAL_ATTRIBUTE, None)
        return tree

    def fit(self, X, y, sample_weight=None):
        t0 = _time.perf_counter()
        self._sklbench_fitting = True
        try:
            result = super().fit(X, y, sample_weight=sample_weight)
        finally:
            del self._sklbench_fitting
            tree_intervals = [
                interval
                for tree in getattr(self, "estimators_", [])
                if (interval := vars(tree).pop(_INTERVAL_ATTRIBUTE, None)) is not None
            ]
        total = _time.perf_counter() - t0

        # `build_trees_time_` is the wall-clock span from the first tree's
        # start to the last tree's finish - i.e. the actual duration of the
        # `Parallel(...)` block, however many workers ran concurrently.
        # `build_trees_cpu_time_` sums each tree's own duration regardless of
        # overlap, so `build_trees_cpu_time_ / build_trees_time_` is a rough
        # parallel-efficiency ratio (close to `n_jobs` when trees scale well).
        n_trees_built = len(tree_intervals)
        build_trees_cpu_time = sum(end - start for start, end in tree_intervals)
        build_trees_time = (
            max(end for _, end in tree_intervals)
            - min(start for start, _ in tree_intervals)
            if tree_intervals
            else 0.0
        )

        self.total_time_ = total
        self.build_trees_time_ = build_trees_time
        self.build_trees_cpu_time_ = build_trees_cpu_time
        self.n_trees_built_ = n_trees_built
        self.avg_tree_time_ = (
            build_trees_cpu_time / n_trees_built if n_trees_built else 0.0
        )
        self.other_time_ = total - build_trees_time
        return result


class RandomForestClassifier(_InstrumentedForestMixin, _RandomForestClassifier):
    pass


class RandomForestRegressor(_InstrumentedForestMixin, _RandomForestRegressor):
    pass
