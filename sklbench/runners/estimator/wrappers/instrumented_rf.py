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


_INTERVALS_ATTRIBUTE = "_sklbench_tree_intervals"
_original_parallel_build_trees = _forest_module._parallel_build_trees


def _timed_parallel_build_trees(*args, **kwargs):
    tree = args[0] if args else kwargs["tree"]
    # The trees of an instrumented forest carry the list of their forest
    # during its fit.
    tree_intervals = getattr(tree, _INTERVALS_ATTRIBUTE, None)
    if tree_intervals is None:
        return _original_parallel_build_trees(*args, **kwargs)
    t0 = _time.perf_counter()
    try:
        return _original_parallel_build_trees(*args, **kwargs)
    finally:
        # One (start, end) pair per tree, appended by whichever worker thread
        # finished it. No lock: `list.append` is atomic, and a lock taken once
        # per tree by every worker would be a contention point at high thread
        # counts, in the thread scaling this wrapper measures.
        tree_intervals.append((t0, _time.perf_counter()))


# Patched once, at import. Forests fitted at the same time in several threads
# (a search with joblib's threading backend) can't each swap this module
# global for the duration of their fit: their swaps interleave and leave the
# wrappers of other fits behind.
_forest_module._parallel_build_trees = _timed_parallel_build_trees


class _InstrumentedForestMixin:
    def _make_estimator(self, append=True, random_state=None):
        tree = super()._make_estimator(append=append, random_state=random_state)
        tree_intervals = getattr(self, _INTERVALS_ATTRIBUTE, None)
        if tree_intervals is not None:
            setattr(tree, _INTERVALS_ATTRIBUTE, tree_intervals)
        return tree

    def fit(self, X, y, sample_weight=None):
        t0 = _time.perf_counter()
        tree_intervals: list[tuple[float, float]] = []
        setattr(self, _INTERVALS_ATTRIBUTE, tree_intervals)
        try:
            result = super().fit(X, y, sample_weight=sample_weight)
        finally:
            delattr(self, _INTERVALS_ATTRIBUTE)
            for tree in getattr(self, "estimators_", []):
                vars(tree).pop(_INTERVALS_ATTRIBUTE, None)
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
