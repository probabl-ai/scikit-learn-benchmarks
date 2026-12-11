from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Any, Callable

from ..envs import (
    effective_openmp_value,
    json_viewer_url,
    openmp_runtime_family,
    openmp_runtime_short_label,
    profile_viewer_url,
)
from ..matching import (
    BenchmarkRecord, Match, MethodResult, fitted_solver, is_real_dataset,
    significant_metric_difference,
)
from ..scripts import script_url
from ..utils import stable_json, without_keys


table_ids = itertools.count()


def _safe_json(value):
    return json.dumps(value, sort_keys=True, default=str).replace("</", "<\\/")


def _format_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _dataset_name(case: dict) -> str:
    data = case.get("data", {})
    return data.get("dataset") or data.get("source") or "unknown"


def _row_key(result: MethodResult, variant: str) -> str:
    record = result.record
    if record is not None and record.record_path is not None:
        return f"{variant}:{record.record_path.as_posix()}"

    case = without_keys(result.case, excluded_names={"method"})
    return stable_json(
        {
            "variant": variant,
            "case": case,
            "hardware": result.hardware_hash,
            "software": result.software_hash,
            "timestamp": result.timestamp_recorded.isoformat(),
        }
    )


def _record_json_url(
    result: MethodResult, json_url_fn: Callable[[Path], str | None]
) -> str | None:
    record = result.record
    if record is None or record.record_path is None:
        return None
    return json_url_fn(record.record_path)


def _profile_url(
    result: MethodResult, profile_url_fn: Callable[[Path], str | None]
) -> str | None:
    record = result.record
    if record is None or record.profile_path is None:
        return None
    return profile_url_fn(record.profile_path)


def _profile_label(record: BenchmarkRecord | None) -> str | None:
    if record is None or record.profile_path is None:
        return None
    # `.prof.gz` comes from the cProfile pass (`_run_cprofile_pass` in
    # sklbench/orchestrator/implementation.py); `.raw.gz`/`.svg` come from py-spy.
    if record.profile_path.name.endswith(".prof.gz"):
        return "cProfile"
    return "py-spy"


def _failed_status(failed_case: dict) -> str:
    return "timed out" if failed_case.get("return_code") == -9 else "failed"


@dataclass(frozen=True)
class RowInputs:
    """Normalizes a live `MethodResult` and a failed `BenchmarkRecord` into
    one shape, so every column getter below is written once and works for
    both (see `_method_result_inputs` / `_failed_record_inputs`)."""

    case: dict
    software_hash: str
    library: str
    category: str
    data_desc: dict
    attributes: dict
    status: str


def _method_result_inputs(result: MethodResult) -> RowInputs:
    return RowInputs(
        case=result.case,
        software_hash=result.software_hash,
        library=result.implementation.library,
        category=result.category,
        data_desc=result.data_desc or {},
        attributes=result.attributes or {},
        status="ok",
    )


def _failed_record_inputs(record: BenchmarkRecord) -> RowInputs:
    generation_kwargs = record.case.get("data", {}).get("generation_kwargs", {}) or {}
    return RowInputs(
        case=record.case,
        software_hash=record.software_hash,
        library=record.implementation.library,
        category=record.category,
        # No run ever happened, so there's no measured data_desc - the
        # config's own declared shape is the closest equivalent, and matches
        # what a successful run of the same case would have reported.
        data_desc={
            "samples": generation_kwargs.get("n_samples"),
            "features": generation_kwargs.get("n_features"),
        },
        attributes={},
        status=_failed_status(record.failed_case or {}),
    )


def _result_params(case: dict) -> dict:
    return case.get("algorithm", {}).get("estimator_params", {}) or {}


# Model params shown in the detailed results table, beyond this the table gets
# too wide to be useful. "solver" is overwritten with the fitted
# `estimator.solver_` (see `fitted_solver`) rather than the requested param,
# since solvers are often auto-selected.
HYPERPARAM_DISPLAY_ALLOWLIST = ["solver", "n_estimators", "n_clusters"]


def _row_hyperparams(inputs: RowInputs) -> dict:
    params = _result_params(inputs.case)
    hyperparams = {}
    for name in HYPERPARAM_DISPLAY_ALLOWLIST:
        if name == "solver":
            solver = fitted_solver(inputs.case, inputs.library, inputs.attributes)
            if solver is not None:
                hyperparams["solver"] = solver
                continue
        if name in params:
            hyperparams[name] = params[name]
    return hyperparams


def default_comparison_key(result: MethodResult) -> str:
    """Groups the table rows of one case."""
    return stable_json(
        without_keys(result.case, excluded_names={"implementation", "max_bins"})
    )


# --- Column value getters -------------------------------------------------
# Each of these computes one column's raw value from RowInputs alone. Add
# one here (plus a ColumnSpec entry below) for any new case/software-derived
# inspection column - see the COLUMNS list's docstring.


def _row_estimator(inputs: RowInputs) -> str:
    return inputs.case.get("algorithm", {}).get("estimator", "unknown")


def _row_dataset(inputs: RowInputs) -> str:
    return _dataset_name(inputs.case)


def _row_columns_kind(inputs: RowInputs) -> str | None:
    """The synthetic tree datasets' column-type mix (e.g. "mix", "binary",
    "continuous", "long-tail") - only set in generation_kwargs for
    tree-based configs (see configs/_synthetic_trees.py, hgb_scalability.py)."""
    return inputs.case.get("data", {}).get("generation_kwargs", {}).get("columns")


def data_layout_label(case: dict, data_desc: dict) -> str | None:
    """The data's memory layout: the config-forced value where a config varies
    it (see configs/_synthetic_linear.py's `order` field), else the measured
    layouts before and after preprocessing as "raw->final" (e.g. "F->C",
    "df->C" - see script_lib/sklbench_script_lib/datasets/__init__.py's `measure_order`).
    Just the final layout for results recorded before `raw_order` existed."""
    forced_order = case.get("data", {}).get("order")
    if forced_order is not None:
        return forced_order
    order = data_desc.get("order")
    raw_order = data_desc.get("raw_order")
    if raw_order is None or order is None:
        return order
    return f"{raw_order}->{order}"


def _row_order(inputs: RowInputs) -> str | None:
    return data_layout_label(inputs.case, inputs.data_desc)


def _short_dtype(dtype: str) -> str:
    return re.sub(r"\bfloat(\d+)\b", r"f\1", dtype)


def data_dtype_label(case: dict, data_desc: dict) -> str | None:
    """The data's dtype, shortened ("f32"), flagging a float64 -> float32
    downcast on a device without float64 (MPS). Measured, or the requested
    dtype for results recorded before the runner measured it."""
    dtype = data_desc.get("measured_dtype") or data_desc.get("dtype")
    if not dtype:
        return None
    label = _short_dtype(dtype)
    fallback = data_desc.get("dtype_fallback_from")
    if fallback:
        device = case.get("implementation", {}).get("device")
        label += f" ({_short_dtype(fallback)} unsupported on {device})"
    return label


def _row_dtype(inputs: RowInputs) -> str | None:
    return data_dtype_label(inputs.case, inputs.data_desc)


def _row_env(inputs: RowInputs) -> dict:
    """The `bench.env` vars this case ran with (e.g. a BLAS thread-count
    sweep via OMP_NUM_THREADS/OPENBLAS_NUM_THREADS - see
    configs/all_models_logistic_lbfgs_only.py) - kept under a top-level "env"
    key by `_case_without_bench` in matching.py, since the rest of "bench" is
    stripped from case identity before it ever reaches this table."""
    return inputs.case.get("env", {}) or {}


def _row_openmp(inputs: RowInputs) -> str:
    """Short "libgomp"/"libomp" label for the OpenMP runtime this row's build
    links against - a build property rather than a case one, but only
    interesting once more than one OpenMP runtime shows up in the same
    table (e.g. comparing a `sklearn-dev` build against `sklearn-dev-libomp`
    - see configs/_utils/implementations.py)."""
    return openmp_runtime_short_label(inputs.software_hash)


def _format_spincount(value: str) -> str:
    """"300000" -> "300k"; anything not a clean multiple of 1000 is left as-is
    (e.g. a value someone hand-set to something odd)."""
    if value.isdigit() and int(value) >= 1000 and int(value) % 1000 == 0:
        return f"{int(value) // 1000}k"
    return value


def _row_omp_active_wait(inputs: RowInputs) -> str | None:
    """The busy-wait knob that actually applies to this row's OpenMP runtime
    family - `GOMP_SPINCOUNT` for GNU libgomp, `KMP_BLOCKTIME` for Intel/LLVM
    OpenMP (see `has_active_wait`) - as a single "spincount=300k" /
    "blocktime=200ms" label, since a build only ever has one of the two
    knobs, never both."""
    family = openmp_runtime_family(inputs.software_hash)
    case_env = inputs.case.get("env")
    if family == "GNU libgomp":
        value = effective_openmp_value(case_env, inputs.software_hash, "GOMP_SPINCOUNT")
        return f"spincount={_format_spincount(value)}" if value is not None else None
    if family == "Intel/LLVM OpenMP":
        value = effective_openmp_value(case_env, inputs.software_hash, "KMP_BLOCKTIME")
        return f"blocktime={value}" if value is not None else None
    return None


def _row_n_samples_for_max_bins(inputs: RowInputs) -> int | None:
    declared = (
        inputs.case.get("data", {}).get("generation_kwargs", {}).get("n_samples")
    )
    return declared if declared is not None else inputs.data_desc.get("samples")


def _row_max_bins(inputs: RowInputs) -> str | None:
    """sklearnex's max_bins setting for tree-based results: "default" (not
    overridden - sklearnex's own default of 255) or "n_samples" (explicitly
    set equal to n_samples, i.e. exact/unbinned splits - see
    configs/_synthetic_trees.py and sklearnex_tree_is_binned in matching.py).
    Empty for sklearn (doesn't vary this param) and for non-tree estimators
    (max_bins isn't a thing for them, same "tree-based" split MethodResult
    uses for `is_sklearnex_tree`)."""
    if inputs.library != "sklearnex" or inputs.category != "tree-based":
        return None
    estimator_params = inputs.case.get("algorithm", {}).get("estimator_params", {})
    if "max_bins" not in estimator_params:
        return "default"
    n_samples = _row_n_samples_for_max_bins(inputs)
    if n_samples is not None and estimator_params["max_bins"] == n_samples:
        return "n_samples"
    return "default"


def _row_search_n_jobs(inputs: RowInputs) -> int | None:
    """`RandomizedSearchCV(n_jobs=...)` for hyper-parameter search results.
    `HPTuning.n_jobs` defaults to 1, which is left out of serialized cases."""
    search = inputs.case.get("hptuning")
    return None if search is None else search.get("n_jobs", 1)


def _row_status(inputs: RowInputs) -> str:
    return inputs.status


class ColumnVisibility(Enum):
    """When a `ColumnSpec` is included in the table at all:
    - ALWAYS: always included.
    - IF_VARIES: only once at least two distinct (formatted) values appear
      across all rows - a column that's constant for the whole table isn't
      worth its width (e.g. "order" when every case happens to use the same
      layout).
    - IF_ANY: only once at least one row's value is truthy - for a field
      that's either meaningfully set or essentially absent, where "varies"
      wouldn't work because every *present* value is expected to differ
      from every other one anyway (e.g. a profile link: each is a distinct
      per-record URL, so a table where every row has one would "vary" even
      though the real question is just "was profiling ever captured?")."""

    ALWAYS = "always"
    IF_VARIES = "if_varies"
    IF_ANY = "if_any"


@dataclass(frozen=True)
class ColumnSpec:
    """One column of the detailed-results table, listed below in `COLUMNS`
    in the exact order they appear on screen - read that list top to bottom
    to see every column the table can show and when.

    `getter`, when set, computes the column's value once per row from
    `RowInputs` alone - the easy path for a new case/software-derived
    inspection column (add a getter above, then one `ColumnSpec` entry to
    `COLUMNS`; nothing else needs to change). Leave it `None` for a column
    whose value some other code already writes into the row dict (fit/predict
    times and speedups from the method loop, profile/JSON links needing the
    caller's URL-building functions - see `_base_row`/`_add_result_method`);
    the entry then serves purely as that column's display/visibility
    declaration.

    `custom_show`, when set, overrides `visibility` with an arbitrary
    `rows -> bool` predicate, for a column none of the three visibility
    modes describes correctly (see `Status` in `COLUMNS`: a table where
    every single row failed shouldn't hide the column just because "failed"
    doesn't *vary* - that's exactly the case it needs to report)."""

    title: str
    field: str
    getter: Callable[[RowInputs], Any] | None = None
    visibility: ColumnVisibility = ColumnVisibility.ALWAYS
    custom_show: Callable[[list[dict]], bool] | None = None
    header_filter: bool = True
    header_sort: bool | None = None
    sorter: str = "string"
    formatter_name: str | None = None
    link_label: str | None = None
    visible: bool | None = None


def _status_column_visible(rows: list[dict]) -> bool:
    return any(row["status"] != "ok" for row in rows)


def _omp_column_visible(field: str) -> Callable[[list[dict]], bool]:
    """OpenMP/OMP-active-wait columns only mean anything for HGB's own
    thread pool (see `_row_openmp`/`_row_omp_active_wait`) - showing them for
    a table of, say, Ridge results would just be noise from whatever build
    happened to run alongside. Visible only once the table has an HGB row
    *and* the value varies across those HGB rows."""

    def _visible(rows: list[dict]) -> bool:
        hgb_rows = [
            row
            for row in rows
            if str(row.get("estimator", "")).startswith("HistGradientBoosting")
        ]
        return bool(hgb_rows) and _varies_across(hgb_rows, field)

    return _visible


@dataclass(frozen=True)
class ColumnGroupSpec:
    """One family of dynamically-named columns, one per key that varies
    across rows (e.g. one column per hyperparameter, one per env var) -
    mixed directly into `COLUMNS` at the position its columns should appear.
    `getter` returns this row's whole `{key: raw_value}` dict; `allowed_keys`
    restricts which keys are even considered (None = every key seen across
    all rows). Every generated column is shown only where it varies - a
    group's whole point is "one column per *varying* key", so there's no
    "always show" mode here."""

    field_prefix: str
    getter: Callable[[RowInputs], dict]
    allowed_keys: list[str] | None = None


COLUMNS: list[ColumnSpec | ColumnGroupSpec] = [
    ColumnSpec(
        "comparison_key",
        "comparison_key",
        visible=False,
        header_filter=False,
        header_sort=False,
    ),
    # Only filled when the caller passes `hardware_label`.
    ColumnSpec("Hardware", "hardware", visibility=ColumnVisibility.IF_ANY),
    # Title is overridden per-call by `variant_column_title`.
    ColumnSpec("Variant name", "variant"),
    # Only filled when the caller passes `env_label`.
    ColumnSpec("Env", "env", visibility=ColumnVisibility.IF_VARIES),
    # Only filled when the caller passes `implementation_label`.
    ColumnSpec("Implementation", "implementation", visibility=ColumnVisibility.IF_VARIES),
    ColumnSpec(
        "Estimator name", "estimator", _row_estimator, ColumnVisibility.IF_VARIES
    ),
    ColumnSpec("Dataset name", "dataset", _row_dataset),
    # n_samples/n_features: initial value below comes from data_desc via the
    # getter, then gets overridden in `_add_result_method` once the "fit"
    # method's result arrives, since that's the more authoritative source.
    ColumnSpec(
        "n_samples",
        "n_samples",
        lambda inputs: inputs.data_desc.get("samples"),
        sorter="number",
    ),
    ColumnSpec(
        "n_features",
        "n_features",
        lambda inputs: inputs.data_desc.get("features"),
        sorter="number",
    ),
    ColumnSpec("columns", "columns", _row_columns_kind, ColumnVisibility.IF_VARIES),
    ColumnSpec("order", "order", _row_order, ColumnVisibility.IF_VARIES),
    ColumnSpec("dtype", "dtype", _row_dtype, ColumnVisibility.IF_VARIES),
    ColumnSpec("max_bins", "max_bins", _row_max_bins, ColumnVisibility.IF_VARIES),
    ColumnSpec(
        "OpenMP", "openmp", _row_openmp, custom_show=_omp_column_visible("openmp")
    ),
    ColumnSpec(
        "OMP active wait",
        "omp_active_wait",
        _row_omp_active_wait,
        custom_show=_omp_column_visible("omp_active_wait"),
    ),
    ColumnGroupSpec("hp", _row_hyperparams, HYPERPARAM_DISPLAY_ALLOWLIST),
    ColumnGroupSpec("env", _row_env),
    ColumnSpec(
        "Status", "status", _row_status, custom_show=_status_column_visible
    ),
    ColumnSpec(
        "outer n_jobs",
        "search_n_jobs",
        _row_search_n_jobs,
        ColumnVisibility.IF_ANY,
        header_filter=False,
        sorter="number",
    ),
    # Set in `_add_result_method` from the "fit" result, with the ratio to
    # the baseline's n_iter when they differ.
    ColumnSpec(
        "n_iter",
        "n_iter",
        visibility=ColumnVisibility.IF_ANY,
        header_filter=False,
        sorter="number",
    ),
    ColumnSpec(
        "fit time",
        "fit_time",
        header_filter=False,
        sorter="number",
        formatter_name="duration",
    ),
    ColumnSpec(
        "fit speed up",
        "fit_speedup",
        header_filter=False,
        sorter="number",
        formatter_name="speedup",
    ),
    ColumnSpec(
        "predict time",
        "predict_time",
        header_filter=False,
        sorter="number",
        formatter_name="duration",
    ),
    ColumnSpec(
        "predict speed up",
        "predict_speedup",
        header_filter=False,
        sorter="number",
        formatter_name="speedup",
    ),
    # Test scores, set in `_add_result_method` (see `SCORE_METRICS`).
    ColumnSpec(
        "ROC AUC",
        "roc_auc",
        visibility=ColumnVisibility.IF_ANY,
        header_filter=False,
        sorter="number",
        formatter_name="score",
    ),
    ColumnSpec(
        "R2",
        "r2",
        visibility=ColumnVisibility.IF_ANY,
        header_filter=False,
        sorter="number",
        formatter_name="score",
    ),
    ColumnSpec(
        "profile link",
        "profile_url",
        visibility=ColumnVisibility.IF_ANY,
        header_filter=False,
        header_sort=False,
        formatter_name="link",
        link_label="profile",
    ),
    ColumnSpec(
        "JSON link",
        "json_url",
        header_filter=False,
        header_sort=False,
        formatter_name="link",
        link_label="JSON",
    ),
    ColumnSpec(
        "script link",
        "script_url",
        visibility=ColumnVisibility.IF_ANY,
        header_filter=False,
        header_sort=False,
        formatter_name="link",
        link_label="script",
    ),
]


def _base_row(
    inputs: RowInputs,
    *,
    comparison_key: str,
    variant: str,
    n_samples: int | None,
    n_features: int | None,
    profile_url: str | None,
    profile_url_label: str | None,
    json_url: str | None,
    script_url: str | None,
) -> dict:
    row = {
        "comparison_key": comparison_key,
        "hardware": None,
        "variant": variant,
        "env": None,
        "implementation": None,
        "real_dataset": is_real_dataset(inputs),
        "n_samples": n_samples,
        "n_features": n_features,
        "n_iter": None,
        "fit_time": None,
        "fit_speedup": None,
        "predict_time": None,
        "predict_speedup": None,
        "roc_auc": None,
        "r2": None,
        "is_baseline": False,
        "profile_url": profile_url,
        "profile_url_label": profile_url_label,
        "json_url": json_url,
        "script_url": script_url,
    }
    for spec in COLUMNS:
        if isinstance(spec, ColumnGroupSpec):
            row[f"__group_{spec.field_prefix}"] = spec.getter(inputs)
        elif spec.getter is not None:
            row[spec.field] = spec.getter(inputs)
    return row


def _new_row(
    result: MethodResult,
    variant: str,
    comparison_key: str,
    json_url_fn: Callable[[Path], str | None],
    profile_url_fn: Callable[[Path], str | None],
) -> dict:
    inputs = _method_result_inputs(result)
    return _base_row(
        inputs,
        comparison_key=comparison_key,
        variant=variant,
        n_samples=inputs.data_desc.get("samples"),
        n_features=inputs.data_desc.get("features"),
        profile_url=_profile_url(result, profile_url_fn),
        profile_url_label=_profile_label(result.record),
        json_url=_record_json_url(result, json_url_fn),
        script_url=script_url(result.record),
    )


def _failed_row_key(record: BenchmarkRecord, variant: str) -> str:
    if record.record_path is not None:
        return f"{variant}:{record.record_path.as_posix()}"
    case = without_keys(record.case, excluded_names={"method"})
    return stable_json(
        {
            "variant": variant,
            "case": case,
            "hardware": record.hardware_hash,
            "software": record.software_hash,
            "timestamp": record.timestamp_recorded.isoformat(),
        }
    )


def _new_failed_row(
    record: BenchmarkRecord,
    variant: str,
    comparison_key: str,
    json_url_fn: Callable[[Path], str | None],
) -> dict:
    inputs = _failed_record_inputs(record)
    return _base_row(
        inputs,
        comparison_key=comparison_key,
        variant=variant,
        n_samples=inputs.data_desc.get("samples"),
        n_features=inputs.data_desc.get("features"),
        profile_url=None,
        profile_url_label=None,
        json_url=json_url_fn(record.record_path) if record.record_path else None,
        script_url=script_url(record),
    )


def _export_row(row: dict) -> dict:
    """A row of the comparison data files: unset fields dropped, column
    group values formatted (the page picks the columns that vary)."""
    for group in COLUMNS:
        if isinstance(group, ColumnGroupSpec):
            key = f"__group_{group.field_prefix}"
            row[key] = {name: _format_value(value) for name, value in row[key].items()}
    return {name: value for name, value in row.items() if value is not None}


def export_result_row(result: MethodResult, comparison_key: int) -> dict:
    return _export_row(
        _new_row(result, None, comparison_key, json_viewer_url, profile_viewer_url)
    )


def export_failed_row(record: BenchmarkRecord, comparison_key: int) -> dict:
    return _export_row(_new_failed_row(record, None, comparison_key, json_viewer_url))


def export_columns() -> list[dict]:
    """`COLUMNS` for `speedup_comparison.js`, which decides what to show from the
    rows of the view, like `detailed_results_table_html`."""
    columns = []
    for spec in COLUMNS:
        if isinstance(spec, ColumnGroupSpec):
            columns.append({"group": spec.field_prefix, "allowedKeys": spec.allowed_keys})
        elif not spec.field.startswith("predict_"):
            columns.append({
                "visibility": "custom" if spec.custom_show else spec.visibility.value,
                "column": _spec_column_dict(spec, title=spec.title),
            })
    return columns


def n_iter_median(result: MethodResult) -> float | None:
    """Median over repeats. A per-repeat value can be a list (e.g.
    LogisticRegression's per-class `n_iter_`), reduced to its max."""
    per_repeat = [
        max(value) if isinstance(value, list) else value
        for value in result.attributes.get("n_iter", [])
    ]
    per_repeat = [value for value in per_repeat if isinstance(value, (int, float))]
    return median(per_repeat) if per_repeat else None


def _format_n_iter(result: MethodResult, base_result: MethodResult | None) -> str | None:
    n_iter = n_iter_median(result)
    if n_iter is None:
        return None
    label = f"{n_iter:.0f}"
    base_n_iter = n_iter_median(base_result) if base_result is not None else None
    if base_n_iter and n_iter != base_n_iter:
        ratio = n_iter / base_n_iter
        label += f" ({ratio:.0f}x)" if ratio >= 10 else f" ({ratio:.2g}x)"
    return label


def _speedup(base_result: MethodResult, result: MethodResult) -> float | None:
    result_time = median(result.times)
    if result_time == 0:
        return math.inf
    return median(base_result.times) / result_time


def _speedup_interval(
    base_result: MethodResult, result: MethodResult
) -> tuple[float, float] | None:
    """Speed-up range spanned by the interquartile ranges of both sides'
    repeat times. Always contains `_speedup`; its width is what the table's
    speed-up formatter (templates.py) uses to show the value as noisy."""
    if len(base_result.times) < 3 or len(result.times) < 3:
        return None
    base_q1, _, base_q3 = quantiles(base_result.times, n=4, method="inclusive")
    q1, _, q3 = quantiles(result.times, n=4, method="inclusive")
    if q1 <= 0 or base_q1 <= 0:
        return None
    return base_q1 / q3, base_q3 / q1


# Row field -> test metric name. Both are higher-is-better.
SCORE_METRICS = {"roc_auc": "ROC AUC", "r2": "R2"}


def _add_scores(
    row: dict,
    result: MethodResult,
    base_result: MethodResult | None,
    scores_comparable: Callable[[MethodResult, MethodResult], bool] | None,
):
    test_metrics = (result.metrics or {}).get("predict", {})
    base_test_metrics = (
        (base_result.metrics or {}).get("predict", {}) if base_result is not None else {}
    )
    for field, metric_name in SCORE_METRICS.items():
        values = [v for v in test_metrics.get(metric_name, []) if isinstance(v, (int, float))]
        if not values:
            continue
        row[field] = mean(values)
        if base_result is None or base_result is result or metric_name not in base_test_metrics:
            continue
        if scores_comparable is not None and not scores_comparable(base_result, result):
            continue
        difference = significant_metric_difference(base_test_metrics[metric_name], values)
        if difference:
            row[f"{field}_cmp"] = "better" if difference > 0 else "worse"


def _add_result_method(
    rows: dict[str, dict],
    *,
    result: MethodResult,
    variant: str,
    comparison_key: str,
    json_url_fn: Callable[[Path], str | None],
    profile_url_fn: Callable[[Path], str | None],
    base_result: MethodResult | None = None,
    hardware_label: Callable[[MethodResult], str] | None = None,
    env_label: Callable[[MethodResult | BenchmarkRecord], str] | None = None,
    implementation_label: Callable[[MethodResult | BenchmarkRecord], str] | None = None,
    is_baseline: bool = False,
    scores_comparable: Callable[[MethodResult, MethodResult], bool] | None = None,
):
    key = _row_key(result, variant)
    row = rows.setdefault(
        key, _new_row(result, variant, comparison_key, json_url_fn, profile_url_fn)
    )
    if hardware_label is not None:
        row["hardware"] = hardware_label(result)
    if env_label is not None:
        row["env"] = env_label(result)
    if implementation_label is not None:
        row["implementation"] = implementation_label(result)
    if is_baseline:
        row["is_baseline"] = True
    _add_scores(row, result, base_result, scores_comparable)
    # Globally unique per row (fit/predict merge into the same row above) -
    # lets a table-row click pin the exact clicked row first among rows
    # sharing its comparison_key (see matchFirstSorter in templates.py).
    row["row_id"] = key
    method = result.method
    if method == "fit":
        row["n_samples"] = result.data_desc.get("samples")
        row["n_features"] = result.data_desc.get("features")
        row["n_iter"] = _format_n_iter(result, base_result)
    row[f"{method}_time"] = median(result.times)
    row[f"{method}_speedup"] = (
        _speedup(base_result, result) if base_result is not None else None
    )
    interval = (
        _speedup_interval(base_result, result)
        if base_result is not None and base_result is not result
        else None
    )
    if interval is not None:
        row[f"{method}_speedup_low"], row[f"{method}_speedup_high"] = interval


def _column_dict(
    title: str,
    field: str,
    *,
    visible: bool | None = None,
    header_filter: bool = False,
    header_sort: bool | None = None,
    sorter: str | None = None,
    formatter_name: str | None = None,
    link_label: str | None = None,
) -> dict:
    column = {"title": title, "field": field}
    if visible is not None:
        column["visible"] = visible
    if header_filter:
        column["headerFilter"] = "list"
        column["headerFilterParams"] = {
            "clearable": True,
            "sort": "asc",
            "valuesLookup": True,
        }
    if header_sort is not None:
        column["headerSort"] = header_sort
    if sorter is not None:
        column["sorter"] = sorter
    if formatter_name is not None:
        column["formatterName"] = formatter_name
    if link_label is not None:
        column["linkLabel"] = link_label
    return column


def _varies_across(rows: list[dict], field: str) -> bool:
    return len({_format_value(row.get(field)) for row in rows}) > 1


def _spec_column_dict(spec: ColumnSpec, *, title: str) -> dict:
    return _column_dict(
        title,
        spec.field,
        visible=spec.visible,
        header_filter=spec.header_filter,
        header_sort=spec.header_sort,
        sorter=spec.sorter,
        formatter_name=spec.formatter_name,
        link_label=spec.link_label,
    )


# Extra dataset header-filter options, mapped to the `real_dataset` value
# they keep (see sklbenchPrepareColumns in templates.py).
DATASET_KIND_FILTERS = {
    "All real datasets": True,
    "All synthetic datasets": False,
}


def _add_dataset_kind_filters(column: dict, rows: list[dict]) -> None:
    if len({row["real_dataset"] for row in rows}) < 2:
        return
    names = sorted({row["dataset"] for row in rows}, key=str.lower)
    column["headerFilterParams"] = {
        "clearable": True,
        "values": [*DATASET_KIND_FILTERS, *names],
    }
    column["datasetKindFilters"] = DATASET_KIND_FILTERS


def _spec_visible(spec: ColumnSpec, rows: list[dict]) -> bool:
    if spec.custom_show is not None:
        return spec.custom_show(rows)
    if spec.visibility is ColumnVisibility.ALWAYS:
        return True
    if spec.visibility is ColumnVisibility.IF_VARIES:
        return _varies_across(rows, spec.field)
    if spec.visibility is ColumnVisibility.IF_ANY:
        return any(row.get(spec.field) for row in rows)
    raise AssertionError(spec.visibility)


def _add_group_ranks(rows: list[dict]) -> None:
    """Sets `group_rank` (order of the rows' comparison_key groups) and
    `within_rank` (order inside a group: the baseline's variant first, then
    each variant's rows together, baseline hardware first), read by the
    table's default sort (see matchFirstSorter in templates.py)."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["comparison_key"], []).append(row)

    def group_sort_key(item):
        key, group_rows = item
        first = group_rows[0]
        return (
            first["estimator"],
            first["dataset"],
            min(row.get("n_samples") or -1 for row in group_rows),
            min(row.get("n_features") or -1 for row in group_rows),
            key,
        )

    for group_rank, (_, group_rows) in enumerate(sorted(groups.items(), key=group_sort_key)):
        baseline_variants = {row["variant"] for row in group_rows if row["is_baseline"]}
        ordered = sorted(
            group_rows,
            key=lambda row: (
                row["variant"] not in baseline_variants,
                row["variant"],
                not row["is_baseline"],
                row["hardware"] or "",
                row["env"] or "",
                row["row_id"],
            ),
        )
        for within_rank, row in enumerate(ordered):
            row["group_rank"] = group_rank
            row["within_rank"] = within_rank


def detailed_results_table_html(
    category: str,
    matches_by_method: dict[str, list[Match]],
    *,
    baseline_label: str | Callable[[MethodResult], str],
    variant_label: Callable[[MethodResult], str],
    comparison_key: Callable[[MethodResult], str] = default_comparison_key,
    failed_records: list[tuple[BenchmarkRecord, str]] = (),
    unmatched_base_results: list[MethodResult] = (),
    unmatched_candidate_results: list[MethodResult] = (),
    open: bool = False,
    collapsible: bool = True,
    variant_column_title: str = "Variant name",
    hardware_label: Callable[[MethodResult], str] | None = None,
    env_label: Callable[[MethodResult | BenchmarkRecord], str] | None = None,
    implementation_label: Callable[[MethodResult | BenchmarkRecord], str] | None = None,
    scores_comparable: Callable[[MethodResult, MethodResult], bool] | None = None,
    default_variant_filter: str | None = None,
    hide_empty_columns: bool = False,
    json_url_fn: Callable[[Path], str | None] = json_viewer_url,
    profile_url_fn: Callable[[Path], str | None] = profile_viewer_url,
) -> str:
    """`hide_empty_columns` is for a table without a baseline, or without
    predict times: it drops the columns that no row has a value for."""
    rows_by_key: dict[str, dict] = {}

    resolve_baseline_label = (
        baseline_label if callable(baseline_label) else (lambda _result: baseline_label)
    )

    for matches in matches_by_method.values():
        for match in matches:
            base = match.base_result
            result = match.matched_result
            _add_result_method(
                rows_by_key,
                result=base,
                base_result=base,
                variant=resolve_baseline_label(base),
                comparison_key=comparison_key(base),
                json_url_fn=json_url_fn,
                profile_url_fn=profile_url_fn,
                hardware_label=hardware_label,
                env_label=env_label,
                implementation_label=implementation_label,
                is_baseline=True,
            )
            _add_result_method(
                rows_by_key,
                result=result,
                base_result=base,
                variant=variant_label(result),
                comparison_key=comparison_key(result),
                json_url_fn=json_url_fn,
                profile_url_fn=profile_url_fn,
                hardware_label=hardware_label,
                env_label=env_label,
                implementation_label=implementation_label,
                scores_comparable=scores_comparable,
            )

    for record, variant in failed_records:
        key = _failed_row_key(record, variant)
        row = _new_failed_row(record, variant, comparison_key(record), json_url_fn)
        row["row_id"] = key
        if env_label is not None:
            row["env"] = env_label(record)
        if implementation_label is not None:
            row["implementation"] = implementation_label(record)
        rows_by_key[key] = row

    # Results whose counterpart failed never appear in `matches_by_method`
    # (find_matches only pairs up results that both succeeded) - add them here so
    # they still show up next to the failed row they'd otherwise have matched.
    # No speedup is computable for either side, since there's no successful
    # counterpart to compare against.
    for result in unmatched_base_results:
        _add_result_method(
            rows_by_key,
            result=result,
            variant=resolve_baseline_label(result),
            comparison_key=comparison_key(result),
            json_url_fn=json_url_fn,
            profile_url_fn=profile_url_fn,
            hardware_label=hardware_label,
            env_label=env_label,
            implementation_label=implementation_label,
            is_baseline=True,
        )

    for result in unmatched_candidate_results:
        _add_result_method(
            rows_by_key,
            result=result,
            variant=variant_label(result),
            comparison_key=comparison_key(result),
            json_url_fn=json_url_fn,
            profile_url_fn=profile_url_fn,
            hardware_label=hardware_label,
            env_label=env_label,
            implementation_label=implementation_label,
        )

    if not rows_by_key:
        return ""

    # Every ColumnGroupSpec (hyperparams, env vars) expands into one
    # Tabulator field per key that varies across rows - resolved once here,
    # then applied uniformly when flattening each row below.
    column_groups = [spec for spec in COLUMNS if isinstance(spec, ColumnGroupSpec)]
    # The "OMP active wait" column already shows these env vars, with the
    # build's default when the case doesn't set them.
    omp_active_wait_spec = next(
        spec for spec in COLUMNS
        if isinstance(spec, ColumnSpec) and spec.field == "omp_active_wait"
    )
    hidden_env_names = (
        {"GOMP_SPINCOUNT", "KMP_BLOCKTIME"}
        if _spec_visible(omp_active_wait_spec, list(rows_by_key.values()))
        else set()
    )
    group_fields: dict[str, dict[str, str]] = {}
    for group in column_groups:
        group_key = f"__group_{group.field_prefix}"
        raw_dicts = [row[group_key] for row in rows_by_key.values()]
        candidate_keys = (
            group.allowed_keys
            if group.allowed_keys is not None
            else sorted({name for raw in raw_dicts for name in raw})
        )
        varying_names = [
            name
            for name in candidate_keys
            if len({_format_value(raw.get(name)) for raw in raw_dicts}) > 1
            and not (group.field_prefix == "env" and name in hidden_env_names)
        ]
        group_fields[group.field_prefix] = {
            name: f"{group.field_prefix}_{index}"
            for index, name in enumerate(varying_names)
        }

    rows = []
    for row in rows_by_key.values():
        for group in column_groups:
            raw = row.pop(f"__group_{group.field_prefix}")
            for name, field in group_fields[group.field_prefix].items():
                row[field] = _format_value(raw.get(name))
        rows.append(row)

    _add_group_ranks(rows)
    rows = sorted(rows, key=lambda row: (row["group_rank"], row["within_rank"]))

    columns = []
    for spec in COLUMNS:
        if isinstance(spec, ColumnGroupSpec):
            columns.extend(
                _column_dict(name, field, header_filter=True, sorter="string")
                for name, field in group_fields[spec.field_prefix].items()
            )
            continue
        if not _spec_visible(spec, rows):
            continue
        if hide_empty_columns and all(row.get(spec.field) is None for row in rows):
            continue
        title = variant_column_title if spec.field == "variant" else spec.title
        column = _spec_column_dict(spec, title=title)
        if spec.field == "dataset":
            _add_dataset_kind_filters(column, rows)
        columns.append(column)

    table_id = f"detailed-results-{next(table_ids)}"
    default_header_filters = (
        {"variant": default_variant_filter} if default_variant_filter else {}
    )
    init_call = (
        f'sklbenchInitTable("{table_id}", {_safe_json(rows)}, '
        f'{_safe_json(columns)}, {_safe_json(default_header_filters)});'
    )
    # `<details open>` alone doesn't fire a "toggle" event on page load, so
    # an eagerly-visible table needs the init call to run unconditionally
    # instead of waiting on that event - a real code-path difference, not
    # just a markup attribute. A non-collapsible table is always eagerly
    # visible for the same reason.
    script = (
        f"<script>{init_call}</script>"
        if open or not collapsible
        else f"""<script>
    document.currentScript.closest("details").addEventListener("toggle", (event) => {{
      if (!event.target.open) {{
        return;
      }}
      {init_call}
    }}, {{once: true}});
  </script>"""
    )
    body = f"""<div id="{table_id}" class="detailed-results-table"></div>
  {script}"""
    if not collapsible:
        return f"""<div class="detailed-results">
  <div class="detailed-results-title">Detailed results</div>
  {body}
</div>"""
    return f"""<details class="detailed-results"{" open" if open else ""}>
  <summary>Detailed results</summary>
  {body}
</details>"""
