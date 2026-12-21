"""What a generated benchmark script imports: the parts of a run that are
bookkeeping rather than the benchmark itself."""

import argparse
from contextlib import ExitStack, contextmanager
import cProfile
import json
import logging
import math
from pathlib import Path
from time import monotonic
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import silhouette_score

from .datasets import load_raw_data, measure_dtype, measure_order, shape_desc
from .metrics import get_subset_metrics_of_estimator, sampled_labels


# Emitted by sklearnex's own dispatcher (`sklearnex._utils.PatchingConditionsChain
# .write_log`, via `sklearnex._device_offload.dispatch`) on every patched method
# call. This is the only reliable oneDAL-vs-fallback signal for estimators whose
# accelerated path never sets a detectable attribute on the estimator instance -
# e.g. LogisticRegression on CPU, which routes through daal4py's
# `logistic_regression_path` monkeypatch and never touches `_onedal_estimator`.
_SKLEARNEX_ONEDAL_LOG_MARKER = "running accelerated version on"
_SKLEARNEX_FALLBACK_LOG_MARKER = "fallback to original Scikit-learn"


class _ListLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def capture_sklearnex_dispatch_log():
    """Capture sklearnex's dispatch decision log lines for the duration of the
    `with` block. Yields the (live-appended) list of captured messages."""
    sklearnex_logger = logging.getLogger("sklearnex")
    handler = _ListLogHandler()
    previous_level = sklearnex_logger.level
    previous_propagate = sklearnex_logger.propagate
    sklearnex_logger.addHandler(handler)
    sklearnex_logger.setLevel(logging.INFO)
    sklearnex_logger.propagate = False
    try:
        yield handler.messages
    finally:
        sklearnex_logger.removeHandler(handler)
        sklearnex_logger.setLevel(previous_level)
        sklearnex_logger.propagate = previous_propagate


def sklearnex_used_onedal(messages: list[str]) -> bool | None:
    """Whether sklearnex actually dispatched to oneDAL, based on captured
    dispatch log lines. `None` when no dispatch decision was captured at all
    (unexpected - e.g. logging got reconfigured elsewhere)."""
    if not messages:
        return None
    if any(_SKLEARNEX_FALLBACK_LOG_MARKER in message for message in messages):
        return False
    return any(_SKLEARNEX_ONEDAL_LOG_MARKER in message for message in messages)


def detected_core_counts() -> dict:
    """Cores joblib sees under the CPU affinity of the process, which the
    orchestrator sets once for the whole script (`bench.cpu_affinity`).

    Under an affinity mask, joblib counts the SMT siblings of a core as
    physical cores (https://github.com/joblib/loky/pull/651): with both
    siblings in the mask, `n_detected_physical_cores` is the logical count.
    No dashboard reads it yet."""
    return {
        "n_detected_physical_cores": joblib.cpu_count(only_physical_cores=True),
        "n_detected_logical_cpus": joblib.cpu_count(only_physical_cores=False),
    }


def _array_like_size(value: Any) -> int | None:
    size = getattr(value, "size", None)
    if isinstance(size, int):
        return size
    if callable(size):
        try:
            size = size()
        except TypeError:
            size = None
        if isinstance(size, int):
            return size
        if isinstance(size, tuple):
            return math.prod(size)

    numel = getattr(value, "numel", None)
    if callable(numel):
        return numel()

    shape = getattr(value, "shape", None)
    if shape is not None:
        return math.prod(shape)
    return None


def _array_like_metadata(value: Any) -> dict | None:
    metadata = {}
    shape = getattr(value, "shape", None)
    if shape is not None:
        metadata["shape"] = list(shape)
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        metadata["dtype"] = str(dtype)
    return metadata or None


def _is_singleton_vector(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    return shape is not None and tuple(shape) == (1,)


def _as_jsonable(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.shape == (1,):
            return _as_jsonable(value.item())
        if value.size <= 16:
            return value.tolist()
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        size = _array_like_size(value)
        if size is not None and size > 16:
            return _array_like_metadata(value)
        try:
            jsonable_value = tolist()
        except (TypeError, ValueError, RuntimeError):
            return _array_like_metadata(value)
        if _is_singleton_vector(value) and isinstance(jsonable_value, list):
            return _as_jsonable(jsonable_value[0])
        return _as_jsonable(jsonable_value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {
            str(key): _as_jsonable(inner_value)
            for key, inner_value in value.items()
            if _as_jsonable(inner_value) is not None
        }
    if isinstance(value, (list, tuple)):
        if len(value) <= 16:
            return [_as_jsonable(inner_value) for inner_value in value]
        return {"length": len(value)}
    return None


def _collect_model_attributes(estimator) -> dict[str, Any]:
    attributes = {}
    for attribute_name in [
        "n_iter_",
        "solver_",
        "n_features_in_",
        "n_outputs_",
        "n_clusters_",
        "n_components_",
        "oob_score_",
    ]:
        if not hasattr(estimator, attribute_name):
            continue
        value = getattr(estimator, attribute_name)
        jsonable = _as_jsonable(value)
        if jsonable is not None:
            attributes[attribute_name.rstrip("_")] = jsonable

    for name, value in vars(estimator).items():
        if not name.endswith("_") or name.startswith("_"):
            # not a public attribute
            continue
        attribute_name = name.rstrip("_")
        if attribute_name.rstrip("_") in attributes:
            # already collected
            continue
        if isinstance(value, (int, float, str)):
            attributes[attribute_name] = _as_jsonable(value)

    return attributes


def load_data(**data_fields) -> tuple:
    """`(X, y)` of the real dataset selected by `data_fields` (fields of a
    case's `data` section), downloaded once and then read from the cache."""
    raw_data, _ = load_raw_data(**data_fields)
    return raw_data["x"], raw_data["y"]


def draw_candidates(space: dict, n_candidates: int, seed: int = 0) -> list[dict]:
    """`n_candidates` distinct random points of `space`, the same on every
    machine (legacy `RandomState` streams don't change across numpy versions).

    `space` maps each parameter to its values. A value that is a dict sets
    the parameters it names instead, for parameters that go together: the
    key of its list is then only a label."""
    names = sorted(space)
    shape = [len(space[name]) for name in names]
    n_points = math.prod(shape)
    if n_points < n_candidates:
        raise ValueError(f"The space has {n_points} points, fewer than {n_candidates}")
    indices = np.random.RandomState(seed).choice(n_points, size=n_candidates, replace=False)
    candidates = []
    # Kept in drawing order: sorted, the fits running at the same time would
    # share most of their parameters.
    for point in zip(*np.unravel_index(indices, shape)):
        candidate = {}
        for name, index in zip(names, point):
            value = space[name][index]
            candidate.update(value if isinstance(value, dict) else {name: value})
        candidates.append(candidate)
    return candidates


@contextmanager
def capture_cv_task_times(search):
    """Yields a list that the fit of `search` fills with the fit and score
    times of each (candidate, split) task. `cv_results_` only keeps their
    mean and standard deviation per candidate."""
    task_times: list[dict] = []
    original_format_results = search._format_results

    # Called once by the search, in the main process, with the results of
    # all the tasks: it works whatever joblib backend ran them.
    def timed_format_results(candidate_params, n_splits, out, more_results=None):
        for i, task in enumerate(out):
            task_times.append(
                {
                    "candidate_index": i // n_splits,
                    "split_index": i % n_splits,
                    "fit_time_s": task["fit_time"],
                    "score_time_s": task["score_time"],
                }
            )
        return original_format_results(candidate_params, n_splits, out, more_results)

    search._format_results = timed_format_results
    try:
        yield task_times
    finally:
        search._format_results = original_format_results


def busy_wait(seconds: float) -> None:
    """Keeps the calling thread busy for `seconds`, before a timed call.

    With a pthreads OpenBLAS, the BLAS threads of the untimed steps (data
    generation, metrics of the previous repeat) keep spinning after the call
    returns, for up to ~280 ms (measured on an Apple M2), and compete with
    the threads of the timed calls. A `sleep` would also wait for them, but
    the calls that follow a sleep are slower.
    """
    end = monotonic() + seconds
    while monotonic() < end:
        pass


def silhouette(pipeline, X, y=None) -> float:
    """Scorer of a clustering pipeline, in the space its last step clusters
    in. A candidate that finds a single cluster gets the worst score: the
    silhouette is not defined for it.

    The silhouette takes a time quadratic in the number of rows: it is
    computed on 10,000 of them when there are more."""
    X_transformed = pipeline[:-1].transform(X)
    labels = pipeline[-1].predict(X_transformed)
    if len(set(labels)) < 2:
        return -1.0
    sample_size = min(10_000, len(labels))
    return silhouette_score(X_transformed, labels, sample_size=sample_size, random_state=0)


class Recorder:
    """Writes one JSON line per repeat, as soon as it finishes, in the format
    the orchestrator and the dashboards read.

    Without `--output-jsonl` (a script run by hand), prints the times instead.
    """

    def __init__(
        self,
        n_runs: int,
        output_jsonl: Path | None = None,
        cprofile_output: Path | None = None,
    ):
        self.n_runs = n_runs
        self.output_jsonl = output_jsonl
        self.cprofile_output = cprofile_output
        self._output = None
        self._profiler = None
        self._dispatch_log = None
        self._dispatch_log_capture = ExitStack()

    @classmethod
    def from_argv(cls, n_runs: int) -> "Recorder":
        """`n_runs` is the case's own number of repeats, used unless
        `--n-runs` is given."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--n-runs", type=int, default=n_runs)
        parser.add_argument("--output-jsonl", type=Path, default=None)
        parser.add_argument("--cprofile-output", type=Path, default=None)
        args = parser.parse_args()
        logging.basicConfig(
            level=logging.WARNING,
            format="%(levelname)s - %(name)s - %(message)s",
        )
        return cls(args.n_runs, args.output_jsonl, args.cprofile_output)

    def __enter__(self) -> "Recorder":
        self._detected_cores = detected_core_counts()
        if self.output_jsonl is not None:
            self._output = self.output_jsonl.open("w", encoding="utf-8")
        if self.cprofile_output is not None:
            self._profiler = cProfile.Profile()
            self._profiler.enable()
        return self

    def __exit__(self, *exc_info) -> None:
        self._dispatch_log_capture.close()
        if self._profiler is not None:
            self._profiler.disable()
            self._profiler.dump_stats(str(self.cprofile_output))
        if self._output is not None:
            self._output.close()

    def repeats(self) -> range:
        return range(self.n_runs)

    def watch_sklearnex_dispatch(self) -> None:
        """Until the next `write`, capture whether sklearnex runs oneDAL or
        falls back to scikit-learn."""
        self._dispatch_log = self._dispatch_log_capture.enter_context(
            capture_sklearnex_dispatch_log()
        )

    def describe_data(
        self,
        X_raw,
        X_train,
        X_test,
        *,
        n_classes: int | None = None,
        dtype_fallback_from: str | None = None,
        float64_unsupported: bool = False,
    ) -> dict:
        """What `write` records about the data: the shapes, layouts and
        dtypes measured on `X_raw` (before preprocessing) and on the subsets
        given to the estimator.

        `float64_unsupported` is for a device without float64, when the script
        can't tell whether the data was float64."""
        raw_order = measure_order(X_raw)
        if float64_unsupported and measure_dtype(X_train) == "float32":
            raw_dtypes = X_raw.dtypes if isinstance(X_raw, pd.DataFrame) else [X_raw.dtype]
            if np.result_type(*raw_dtypes) == np.float64:
                dtype_fallback_from = "float64"

        data_desc = {}
        for step, subset in (("fit", X_train), ("predict", X_test)):
            data_desc[step] = {
                "order": measure_order(subset),
                "raw_order": raw_order,
                "measured_dtype": measure_dtype(subset),
                **shape_desc(subset),
            }
            if dtype_fallback_from is not None:
                data_desc[step]["dtype_fallback_from"] = dtype_fallback_from
        data_desc["preprocessing"] = {
            **shape_desc(X_raw),
            "raw_order": raw_order,
            "order": data_desc["fit"]["order"],
        }
        if n_classes is not None:
            for step_desc in data_desc.values():
                step_desc["n_classes"] = n_classes
        return data_desc

    def quality_metrics(self, task: str, model, X_train, y_train, X_test, y_test) -> dict:
        return {
            "fit": get_subset_metrics_of_estimator(task, "training", model, (X_train, y_train)),
            "predict": get_subset_metrics_of_estimator(task, "inference", model, (X_test, y_test)),
        }

    def write(self, model, *, times: dict, metrics: dict, data_desc: dict, seeds: dict) -> None:
        """`times` are in seconds."""
        attributes = _collect_model_attributes(model)
        if self._dispatch_log is not None:
            self._dispatch_log_capture.close()
            # sklearnex silently falls back to stock sklearn per-estimator when
            # oneDAL doesn't support the given params/data (e.g. RandomForestClassifier
            # with class_weight="balanced_subsample"), so a "sklearnex" record isn't
            # necessarily measuring oneDAL acceleration. `_onedal_estimator` is set by
            # most estimators' accelerated path but not all - e.g. LogisticRegression
            # on CPU routes through daal4py and never sets it - so prefer sklearnex's
            # own dispatch log when available and fall back to the attribute check.
            used_onedal = sklearnex_used_onedal(self._dispatch_log)
            if used_onedal is None:
                used_onedal = hasattr(model, "_onedal_estimator")
            attributes["has_onedal_estimator"] = used_onedal
            self._dispatch_log = None

        row = {
            "data_desc": data_desc,
            "time_ms": {step: 1000 * seconds for step, seconds in times.items()},
            "metrics": metrics,
            "attributes": attributes,
            "random_state": seeds,
            "detected_cores": self._detected_cores,
        }
        labels = sampled_labels(model)
        if labels is not None:
            row["sampled_labels"] = labels
        if self._output is None:
            print({step: round(ms, 3) for step, ms in row["time_ms"].items()})
            return
        self._output.write(json.dumps(row, default=_as_jsonable) + "\n")
        self._output.flush()

    def write_search(self, search, X, y, *, duration: float, task_times: list[dict]) -> None:
        """`search` is a fitted search over pipelines, `duration` the time of
        its fit in seconds, `task_times` come from `capture_cv_task_times`."""
        scoring = search.scoring if isinstance(search.scoring, str) else search.scoring.__name__
        # Shape seen by the estimator, after the preprocessing of the best candidate.
        best_preprocessor = clone(search.estimator).set_params(**search.best_params_)[:-1]
        fit_n_features = best_preprocessor.fit_transform(X, y).shape[1]
        row = {
            "data_desc": {
                "raw": {"n_samples": len(X), "n_features": X.shape[1]},
                "fit": {"n_samples": len(X), "n_features": fit_n_features},
            },
            "duration_s": duration,
            # Fits running at a time: a script may work it out from the machine.
            "n_jobs": joblib.effective_n_jobs(search.n_jobs),
            "scoring": scoring,
            "best_score": float(search.best_score_),
            "cv_task_times": task_times,
        }
        if self._output is None:
            print({"duration_s": round(duration, 3), "best_score": row["best_score"]})
            return
        self._output.write(json.dumps(row) + "\n")
        self._output.flush()
