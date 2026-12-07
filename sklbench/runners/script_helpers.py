"""What a generated benchmark script (see `sklbench/codegen`) imports: the
parts of a run that are bookkeeping rather than the benchmark itself."""

import argparse
from contextlib import ExitStack, contextmanager
import cProfile
import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import silhouette_score

from ..config import Data
from .datasets import _measure_order, _shape_desc, load_raw_data
from .datasets.transformer import measure_dtype
from .estimator.loading import capture_sklearnex_dispatch_log, sklearnex_used_onedal
from .estimator.metrics import get_subset_metrics_of_estimator



def detected_core_counts() -> dict:
    """Cores joblib sees under the process's current CPU affinity (e.g. a
    benchmark case's `cpu_affinity`, applied once for the whole runner
    subprocess). Fixed for the life of the process - call this once per case
    run, not once per timed call: it can't differ between `fit` and
    `predict`, or between repeats of the same case.

    Known limitation: upstream joblib's `cpu_count(only_physical_cores=True)`
    doesn't collapse SMT/hyper-threading siblings when the restriction comes
    from CPU affinity rather than from the OS's own core count - see
    https://github.com/joblib/loky/pull/651. So on hybrid/SMT hardware,
    `n_detected_physical_cores` is inflated to the logical count whenever a
    case's `cpu_affinity` includes both siblings of a physical core (e.g. the
    `with_siblings=True` cases in `models_scalability.py`/
    `hgb_scalability.py`). Not currently read by any dashboard/reporting
    code - just recorded here - so this is silently wrong metadata rather
    than a behavior bug, but fix this call site (or land #651) before
    anything starts consuming it for per-core normalization."""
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
        if attribute_name == "support_vectors_" and value is not None:
            value = len(value)
        jsonable = _as_jsonable(value)
        if jsonable is not None:
            attributes[attribute_name.rstrip("_")] = jsonable

    # XXX: for sklearnex this is to slow:
    # if hasattr(estimator, "estimators_") and hasattr(estimator.estimators_[0], "tree_"):
    #     attributes["avg_n_leaves"] = statistics.mean(
    #         tree.tree_.n_leaves for tree in estimator.estimators_
    #     )
    #     attributes["avg_max_depth"] = statistics.mean(
    #         tree.tree_.max_depth for tree in estimator.estimators_
    #     )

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
    raw_data, _ = load_raw_data(Data(**data_fields))
    return raw_data["x"], raw_data["y"]


def describe_data(
    X_raw,
    X_train,
    X_test,
    *,
    format: str | None = None,
    order: str | None = None,
    dtype: str | None = None,
    n_classes: int | None = None,
    dtype_fallback_from: str | None = None,
    float64_unsupported: bool = False,
) -> dict:
    """What `Recorder.write` records about the data: the shapes, layouts and
    dtypes measured on `X_raw` (before preprocessing) and on the subsets
    given to the estimator, next to the `format`, `order` and `dtype` the
    case asked for.

    `float64_unsupported` is for a device without float64, when the script
    can't tell whether the data was float64."""
    raw_order = _measure_order(X_raw)
    if float64_unsupported and measure_dtype(X_train) == "float32":
        raw_dtypes = X_raw.dtypes if isinstance(X_raw, pd.DataFrame) else [X_raw.dtype]
        if np.result_type(*raw_dtypes) == np.float64:
            dtype_fallback_from = "float64"

    data_desc = {}
    for step, subset in (("fit", X_train), ("predict", X_test)):
        data_desc[step] = {
            "format": format,
            "order": order or _measure_order(subset),
            "raw_order": raw_order,
            "dtype": dtype,
            "measured_dtype": measure_dtype(subset),
            **_shape_desc(subset),
        }
        if dtype_fallback_from is not None:
            data_desc[step]["dtype_fallback_from"] = dtype_fallback_from
    data_desc["preprocessing"] = {
        **_shape_desc(X_raw),
        "raw_order": raw_order,
        "order": data_desc["fit"]["order"],
    }
    if n_classes is not None:
        for step_desc in data_desc.values():
            step_desc["n_classes"] = n_classes
    return data_desc


def quality_metrics(task: str, model, X_train, y_train, X_test, y_test) -> dict:
    return {
        "fit": get_subset_metrics_of_estimator(task, "training", model, (X_train, y_train)),
        "predict": get_subset_metrics_of_estimator(task, "inference", model, (X_test, y_test)),
    }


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


def silhouette(pipeline, X, y=None) -> float:
    """Scorer of a clustering pipeline, in the space its last step clusters
    in. A candidate that finds a single cluster gets the worst score: the
    silhouette is not defined for it."""
    X_transformed = pipeline[:-1].transform(X)
    labels = pipeline[-1].predict(X_transformed)
    if len(set(labels)) < 2:
        return -1.0
    return silhouette_score(X_transformed, labels)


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
            "scoring": scoring,
            "best_score": float(search.best_score_),
            "cv_task_times": task_times,
        }
        if self._output is None:
            print({"duration_s": round(duration, 3), "best_score": row["best_score"]})
            return
        self._output.write(json.dumps(row) + "\n")
        self._output.flush()
