from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cached_property
import math
from pathlib import Path
import json
import re
from statistics import mean, median, stdev
from typing import Any, Sequence

from sklearn.metrics import adjusted_rand_score

from .provenance import summarize_sources
from .utils import stable_json, without_keys


RESULT_FILE_RE = re.compile(r"^(?:.+_)?(\d{8}T\d{6}(?:\d{6})?Z)\.json$")
# Hardware hashes of the same machine, mapped to the one dashboards know it by
# (`dashboards.HARDWARE_NAMES`). The hardware env includes GPU driver
# versions, so a driver update alone mints a new hash.
HARDWARE_HASH_ALIASES = {
    "37bc7b": "3b5e61",  # Intel Core Ultra laptop, Level Zero 1.15 -> 1.17
    "876fd3": "3b5e61",  # Intel Core Ultra laptop, Level Zero 1.17 -> 1.18
    "4cfda5": "3b5e61",  # same drivers as 876fd3, GPUs listed in another order
    "005ed3": "332097",  # Intel Core Ultra desktop, GPUs listed in another order
    "51bec0": "d189c4",  # NVIDIA L4 VM, driver 595.91 -> 595.112
    # Xeon server, captured by orchestrators pinned to one core
    # (gbdt_pareto_single_thread.py), which see 1 physical core.
    "7e7d2b": "534824",
}
METRIC_ABS_TOLERANCE_FLOOR = 0.01
METRIC_REL_TOLERANCE_FLOOR = 0.01
METRIC_STD_TOLERANCE_FACTOR = 3  # TODO: should be based on number of runs:
# 3 std tol over the mean of e.g. 7 runs is quite a lot
# 2 should be enough for 7 runs; 2.5 for1.959963984540 3 runs; 3 for 2 runs
# this risks hiding bad matches

# Adjusted Rand index with the baseline under which two clusterings are reported as
# different. HDBSCAN breaks ties between equal distances arbitrarily: two runs of
# scikit-learn on shuffled rows get ~0.95.
MIN_ARI = {"DBSCAN": 0.98, "HDBSCAN": 0.9}


@dataclass
class Implementation:
    library: str
    device: str | None
    data_library: str | None

    @property
    def short_name(self):
        if self.device in (None, "default"):
            return self.library
        if self.library == "sklearn":
            if self.data_library is not None:
                return f"{self.library}-{self.data_library}-{self.device}"
        return f"{self.library}-{self.device}"


def _category_of(case: dict) -> str:
    algo = case["algorithm"]["estimator"]
    if "Forest" in algo or "Tree" in algo or "Boosting" in algo:
        return "tree-based"
    elif algo == "KMeans" or algo.endswith("DBSCAN"):
        return "clustering"
    elif algo == "PCA" or algo.startswith("KNeighbors"):
        return "others"
    else:
        return "linear"


def matches_source_configs(case: dict, source_configs: Sequence[str]) -> bool:
    """Whether `case` was produced by one of `source_configs` (repo-relative
    paths, e.g. "configs/hgb_scalability.py" - see `SOURCE_CONFIGS` on each
    `dashboards/gen_*.py` module), per the `metadata.source_config` stamp
    `sklbench.config.loader.load_cases_from_script` adds at load time. This
    is how each dashboard picks its own results out of the shared
    `results/records/` pool, in place of the previous ad-hoc, per-dashboard
    shape/metadata sniffing."""
    return case.get("metadata", {}).get("source_config") in source_configs


def is_real_dataset(result: "MethodResult | BenchmarkRecord") -> bool:
    """Whether this case runs against a named real dataset
    (`configs/_real_datasets.py`) rather than synthetic data - real datasets
    are the only ones with a `preprocessing` phase worth timing (see
    `add_preprocessing_time`)."""
    return bool(result.case.get("data", {}).get("dataset"))


def add_preprocessing_time(results: list["MethodResult"]) -> list["MethodResult"]:
    """Folds each `fit` result's matching `preprocessing` phase (same
    benchmark record, times summed per repeat) into its times, so
    `Match.speedup` computed from the returned list reflects fit time
    including preprocessing. Results with no matching `preprocessing` result
    (synthetic data, or a real-dataset case with `preprocessing_kind=None`)
    pass through unchanged, as do non-`fit` results.

    Every repeat's row is written to the results file only once fit and
    predict both completed (see `run_case_to_jsonl`), so a `fit` result and
    its record's `preprocessing` result always have the same number of times,
    recorded in the same repeat order - safe to sum pairwise by index.
    """
    preprocessing_by_record = {
        id(result.record): result
        for result in results
        if result.method == "preprocessing"
    }
    combined = []
    for result in results:
        preprocessing = (
            preprocessing_by_record.get(id(result.record))
            if result.method == "fit"
            else None
        )
        if preprocessing is None:
            combined.append(result)
            continue
        combined.append(
            replace(
                result,
                times=[
                    fit_time + preprocessing_time
                    for fit_time, preprocessing_time in zip(
                        result.times, preprocessing.times
                    )
                ],
            )
        )
    return combined


@dataclass
class BenchmarkRecord:
    hardware_hash: str
    software_hash: str
    timestamp_recorded: datetime
    case: dict
    runs: list[dict]
    record_path: Path | None = None
    profile_path: Path | None = None
    failed_case: dict | None = None
    ci_run_url: str | None = None
    # Hash of the script that ran, see `sklbench.reporting.scripts`.
    script: dict | None = None
    # Commit of this repository that ran the case.
    repository: dict | None = None
    cpu_affinity: list[int] | None = None

    @property
    def implementation(self) -> Implementation:
        implementation = self.case["implementation"]
        return Implementation(
            library=implementation.get("library"),
            device=implementation.get("device"),
            data_library=implementation.get("data_library"),
        )

    @property
    def category(self) -> str:
        return _category_of(self.case)


@dataclass
class MethodResult:
    # No support for functions for now.

    hardware_hash: str
    software: str  # pixi env name
    software_hash: str
    method: str  # fit/predict
    timestamp_recorded: datetime
    case: dict  # case without "bench" (its "env" is kept, see _case_without_bench)
    times: list[float]  # in ms
    data_desc: dict
    metrics: dict[str, dict[str, list[Any]]]
    attributes: dict = field(default_factory=dict)
    logs: dict = field(default_factory=dict)
    record: BenchmarkRecord | None = None
    # One string per repeat, see `sklbench_script_lib.metrics.sampled_labels`.
    sampled_labels: list[str] = field(default_factory=list)

    @property
    def implementation(self) -> Implementation:
        implementation = self.case["implementation"]
        return Implementation(
            library=implementation.get("library"),
            device=implementation.get("device"),
            data_library=implementation.get("data_library"),
        )

    @property
    def category(self) -> str:
        return _category_of(self.case)

    @property
    def is_sklearnex_tree(self) -> bool:
        return (
            self.implementation.library == "sklearnex"
            and self.category == "tree-based"
        )

    @property
    def is_sklearnex_fallback(self) -> bool:
        """Whether sklearnex silently fell back to stock scikit-learn for this
        result (no oneDAL acceleration), per `has_onedal_estimator` recorded in
        `script_lib/sklbench_script_lib/helpers.py`."""
        if self.implementation.library != "sklearnex":
            return False
        values = self.attributes.get("has_onedal_estimator")
        return bool(values) and not all(values)

    @property
    def minimal_match_key(self) -> str:
        """
        If two results don't share the same minimal_match_key, it will
        never makes sense to compare them.

        `source_config` is excluded so that a subset config (e.g.
        configs/all_models_16gb.py or configs/all_models_cuml_only.py)
        matches its parent's identical cases.
        """
        case = without_keys(
            self.case,
            excluded_names={"implementation", "max_bins", "source_config"},
        )
        case["method"] = self.method
        return stable_json(case)

    @property
    def full_match_key(self) -> str:
        """
        If two results share the same full_match_key, it's not useful to include
        both in a given plot.
        """
        return stable_json(
            {
                **self.case,
                "method": self.method,
                "hardware": self.hardware_hash,
                "software": self.software_hash,
            }
        )


def _parse_result_timestamp(path: Path) -> datetime:
    match = RESULT_FILE_RE.match(path.name)
    if not match:
        raise ValueError(f"Result filename '{path}' does not end with _<datetime>.json")
    timestamp = match.group(1)
    date_format = "%Y%m%dT%H%M%S%fZ" if len(timestamp) > 16 else "%Y%m%dT%H%M%SZ"
    return datetime.strptime(timestamp, date_format).replace(tzinfo=timezone.utc)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_values(values: list[Any]) -> list[float] | None:
    if not values or not all(_is_number(value) for value in values):
        return None
    return [float(value) for value in values]


def _metric_tolerance(base_values: list[float]) -> float:
    base_mean = mean(base_values)
    base_std = stdev(base_values) if len(base_values) >= 2 else 0.0
    return max(
        METRIC_STD_TOLERANCE_FACTOR * base_std,
        METRIC_ABS_TOLERANCE_FLOOR,
        METRIC_REL_TOLERANCE_FLOOR * abs(base_mean),
    )


def significant_metric_difference(base_values: list[Any], values: list[Any]) -> float:
    """Mean of `values` minus mean of `base_values`, or 0.0 when it's within
    the tolerance `Match.metrics_differences` uses (or either side isn't
    numeric)."""
    numeric_base = _numeric_values(base_values)
    numeric = _numeric_values(values)
    if numeric_base is None or numeric is None:
        return 0.0
    difference = mean(numeric) - mean(numeric_base)
    return difference if abs(difference) > _metric_tolerance(numeric_base) else 0.0


def mean_ari(base_result: MethodResult, result: MethodResult) -> float | None:
    """Mean over repeats of the adjusted Rand index between the clusters of two
    results. `None` when either has no labels (other estimators, old records)."""
    scores = [
        adjusted_rand_score(base_labels.split(), labels.split())
        for base_labels, labels in zip(base_result.sampled_labels, result.sampled_labels)
    ]
    return mean(scores) if scores else None


def _short_metric_value(value: float) -> str:
    return f"{value:.3g}"


def _first_non_empty_logs(rows: list[dict]) -> dict:
    empty_logs = {"stdout": "", "stderr": ""}
    for row in rows:
        logs = row.get("logs", {}) or {}
        stdout = str(logs.get("stdout", ""))
        stderr = str(logs.get("stderr", ""))
        if stdout or stderr:
            return {"stdout": stdout, "stderr": stderr}
    return empty_logs


def _runs_to_values(runs: list[dict]) -> dict:
    values = {
        "time_ms": {},
        "data_desc": {},
        "metrics": {},
        "attributes": {},
        "sampled_labels": [],
    }
    for run in runs:
        if "sampled_labels" in run:
            values["sampled_labels"].append(run["sampled_labels"])

        for method, time_ms in run.get("time_ms", {}).items():
            values["time_ms"].setdefault(method, []).append(float(time_ms))

        # Keep the first repeat's: real datasets are re-split per repeat, so
        # the encoded `features` count can differ between repeats.
        for method, data_desc in run.get("data_desc", {}).items():
            values["data_desc"].setdefault(method, data_desc)

        for method, method_metrics in run.get("metrics", {}).items():
            metric_values = values["metrics"].setdefault(method, {})
            for metric_name, metric_value in method_metrics.items():
                metric_values.setdefault(metric_name, []).append(metric_value)

        for name, value in (run.get("attributes", {}) or {}).items():
            attribute_values = values["attributes"].setdefault(name, [])
            if stable_json(value) not in {
                stable_json(existing) for existing in attribute_values
            }:
                attribute_values.append(value)

    return values


def _case_without_bench(raw_case: dict) -> dict:
    """Strips the "bench" section (run mechanics: n_runs, time_limit,
    cpu_affinity, profiling flags - none of which should affect case identity or
    be shown in reports) while keeping `bench.env` under a top-level "env"
    key. Env vars are the one bench.* field that can change what's actually
    measured (e.g. a BLAS thread-count sweep via
    OMP_NUM_THREADS/OPENBLAS_NUM_THREADS - see
    configs/all_models_logistic_lbfgs_only.py), so they need to keep taking
    part in case matching (`MethodResult.minimal_match_key`/`full_match_key`)
    and be displayable (see `_row_env` in `sklbench/reporting/html/table.py`)."""
    env = (raw_case.get("bench") or {}).get("env") or {}
    case = without_keys(raw_case, excluded_names={"bench"})
    if env:
        case["env"] = env
    return case


def read_benchmark_records(path=None) -> list[BenchmarkRecord]:
    """
    Read one-record-per-case benchmark files from `path`, defaulting to ./results/.
    """
    results_root = Path(path) if path is not None else Path("results")
    records_root = results_root / "records"
    profiles_root = results_root / "profiles"
    records: list[BenchmarkRecord] = []

    for result_path in sorted(records_root.glob("*.json")):
        if not RESULT_FILE_RE.match(result_path.name):
            continue

        with open(result_path, "r") as f:
            content = f.read()
        try:
            result_file = json.loads(content)
        except json.JSONDecodeError as e:
            if content.startswith("version https://git-lfs.github.com/spec/"):
                raise RuntimeError(
                    f"{result_path} is an unfetched Git LFS pointer, not the "
                    "actual result file. You likely forgot to `git lfs pull` "
                    "(see CONTRIBUTING.md > Previewing Dashboards Locally)."
                ) from e
            raise

        hardware_hash = HARDWARE_HASH_ALIASES.get(
            result_file["hardware_hash"], result_file["hardware_hash"]
        )
        software_hash = result_file["software_hash"]
        timestamp = _parse_result_timestamp(result_path)
        profile_path = profiles_root / f"{result_path.stem}.raw.gz"
        if not profile_path.exists():
            profile_path = profiles_root / f"{result_path.stem}.svg"
            if not profile_path.exists():
                profile_path = profiles_root / f"{result_path.stem}.prof.gz"
                if not profile_path.exists():
                    profile_path = None

        records.append(
            BenchmarkRecord(
                hardware_hash=hardware_hash,
                software_hash=software_hash,
                timestamp_recorded=timestamp,
                case=_case_without_bench(result_file["case"]),
                runs=result_file.get("results", []),
                record_path=result_path,
                profile_path=profile_path,
                failed_case=result_file.get("failed_case"),
                ci_run_url=result_file.get("ci_run_url"),
                script=result_file.get("script"),
                repository=result_file.get("repository"),
                cpu_affinity=(result_file["case"].get("bench") or {}).get("cpu_affinity"),
            )
        )

    return records


def read_failed_records(path=None) -> list[BenchmarkRecord]:
    """
    Records where the benchmark case failed (crashed or timed out) before
    producing any timing data. Cases that partially completed before failing
    still produce `MethodResult`s via `read_all_results` (from whichever runs
    did complete) and are not included here.
    """
    return [
        record
        for record in read_benchmark_records(path)
        if record.failed_case is not None and not record.runs
    ]


def method_results_from_records(records: list[BenchmarkRecord]) -> list[MethodResult]:
    results: list[MethodResult] = []
    for record in records:
        values = _runs_to_values(record.runs)
        logs = _first_non_empty_logs(record.runs)

        for method, times in values["time_ms"].items():
            results.append(
                MethodResult(
                    hardware_hash=record.hardware_hash,
                    software=record.software_hash,
                    software_hash=record.software_hash,
                    method=method,
                    timestamp_recorded=record.timestamp_recorded,
                    case=record.case,
                    times=times,
                    data_desc=values["data_desc"][method],
                    metrics=values["metrics"],
                    attributes=values["attributes"],
                    logs=logs,
                    record=record,
                    sampled_labels=values["sampled_labels"],
                )
            )
    return results


def read_all_results(path=None) -> list[MethodResult]:
    """
    path defaults to ./results/

    Read all available results and de-duplicates redundant results, i.e.
    results with the same `full_match_key` (keep the latest).
    """
    results = method_results_from_records(read_benchmark_records(path))

    latest_by_key: dict[str, MethodResult] = {}
    for result in results:
        current = latest_by_key.get(result.full_match_key)
        if current is None or result.timestamp_recorded > current.timestamp_recorded:
            latest_by_key[result.full_match_key] = result
    return list(latest_by_key.values())


@dataclass(frozen=True)
class MatchWarning:
    icon: str
    message: str
    short_message: str | None = None
    # Stable identity for plot grouping. Presentation text must not decide
    # whether a point is treated as a binned-split comparison.
    kind: str | None = None


@dataclass(frozen=True)
class MetricDifference:
    method: str
    metric_name: str
    base_repr: str
    target_repr: str


@dataclass(frozen=True)
class Match:
    base_result: MethodResult
    matched_result: MethodResult
    warnings: list[MatchWarning]

    @staticmethod
    def comparable_metrics(metrics: dict) -> dict:
        metrics = {
            method: dict(method_metrics)
            for method, method_metrics in metrics.items()
        }

        # for regression, we pop RMSE, as it's redundant with R2 but
        # depends on the variance of y, which makes the comparison harder to do.
        for method_metrics in metrics.values():
            if "R2" in method_metrics and "RMSE" in method_metrics:
                method_metrics.pop("RMSE")
            # Only in old records.
            method_metrics.pop("homogeneity", None)
            method_metrics.pop("completeness", None)
        return metrics

    def _metric_difference(
        self,
        method: str,
        metric_name: str,
        base_values: list[Any],
        matched_values: list[Any],
    ) -> MetricDifference | None:
        numeric_base = _numeric_values(base_values)
        numeric_matched = _numeric_values(matched_values)
        if numeric_base is None or numeric_matched is None:
            if base_values != matched_values:
                return MetricDifference(
                    method, metric_name, str(base_values), str(matched_values)
                )
            return None

        base_mean = mean(numeric_base)
        matched_mean = mean(numeric_matched)
        tolerance = _metric_tolerance(numeric_base)
        if abs(matched_mean - base_mean) > tolerance:
            return MetricDifference(
                method,
                metric_name,
                _short_metric_value(base_mean),
                _short_metric_value(matched_mean),
            )
        return None

    @cached_property
    def metrics_differences(self) -> list[MetricDifference]:
        if self.base_result.method != "fit":
            return []

        differences = []
        base_metrics = self.comparable_metrics(self.base_result.metrics)
        matched_metrics = self.comparable_metrics(self.matched_result.metrics)

        for method in sorted(set(base_metrics) | set(matched_metrics)):
            if method not in base_metrics:
                differences.append(MetricDifference(method, "*", "(missing)", "(present)"))
                continue
            if method not in matched_metrics:
                differences.append(MetricDifference(method, "*", "(present)", "(missing)"))
                continue

            base_method_metrics = base_metrics[method]
            matched_method_metrics = matched_metrics[method]
            for metric_name in sorted(
                set(base_method_metrics) | set(matched_method_metrics)
            ):
                if metric_name not in base_method_metrics:
                    differences.append(
                        MetricDifference(
                            method,
                            metric_name,
                            "(missing)",
                            str(matched_method_metrics[metric_name]),
                        )
                    )
                    continue
                if metric_name not in matched_method_metrics:
                    differences.append(
                        MetricDifference(
                            method,
                            metric_name,
                            str(base_method_metrics[metric_name]),
                            "(missing)",
                        )
                    )
                    continue

                difference = self._metric_difference(
                    method,
                    metric_name,
                    base_method_metrics[metric_name],
                    matched_method_metrics[metric_name],
                )
                if difference is not None:
                    differences.append(difference)

        ari = mean_ari(self.base_result, self.matched_result)
        estimator = self.base_result.case["algorithm"]["estimator"]
        if ari is not None and ari < MIN_ARI[estimator]:
            differences.append(MetricDifference("fit", "ARI", "1", _short_metric_value(ari)))
        return differences

    @property
    def metrics_match(self) -> bool:
        return not self.metrics_differences

    @property
    def speedup(self) -> float:
        matched_time = median(self.matched_result.times)
        if matched_time == 0:
            return math.inf
        return median(self.base_result.times) / matched_time


SKLEARNEX_BINS_WARNING = MatchWarning(
    icon="🧺",
    short_message="histogram-based splits",
    message=(
        "Scikit-learn intelex uses binning & histogram-based splits "
        "while scikit-learn doesn't"
    ),
    kind="histogram-splits",
)
# Kept so existing imports of the old name still resolve.
MAX_BINS_WARNING = SKLEARNEX_BINS_WARNING

CUML_RF_BINS_WARNING = MatchWarning(
    icon="🧺",
    short_message="quantile-based splits",
    message=(
        "cuML Random Forest uses quantile-based split candidates "
        "(n_bins=256 in these benchmarks), while scikit-learn searches exact "
        "split thresholds"
    ),
    kind="quantile-splits",
)

_CUML_RANDOM_FOREST_ESTIMATORS = {
    "RandomForestClassifier",
    "RandomForestRegressor",
}
BINNED_SPLIT_WARNING_KINDS = {"histogram-splits", "quantile-splits"}


CPU_FALLBACK_WARNING = MatchWarning(
    icon="↩",
    short_message="CPU fallback",
    message="Some operations fell back to CPU according to benchmark logs",
)


def _logs_text(result: MethodResult) -> str:
    return "\n".join(str(result.logs.get(stream, "")) for stream in ("stdout", "stderr"))


def has_cpu_fallback_warning(result: MethodResult) -> bool:
    text = _logs_text(result).lower()
    return (
        "fallback from xpu to cpu" in text
        or ("aten op fallback" in text and "cpu" in text)
        # pytorch's MPS backend (see PYTORCH_ENABLE_MPS_FALLBACK in
        # pixi.toml) prints this - only once per unsupported op per process
        # (TORCH_WARN_ONCE), not once per repeat - whenever an op it doesn't
        # implement for MPS silently runs on the CPU instead, e.g.
        # "The operator 'aten::linalg_svd' is not currently supported on
        # the MPS backend and will fall back to run on the CPU."
        or "not currently supported on the mps backend" in text
    )


def append_cpu_fallback_warning(result: MethodResult, warnings: list):
    if result.implementation.device not in {"cuda", "gpu", "xpu", "mps"}:
        return
    if has_cpu_fallback_warning(result):
        warnings.append(CPU_FALLBACK_WARNING)


def is_sklearnex_tree(result: "MethodResult | BenchmarkRecord") -> bool:
    return result.implementation.library == "sklearnex" and result.category == "tree-based"


def sklearnex_tree_is_binned(result: MethodResult | BenchmarkRecord) -> bool:
    """Whether this is a sklearnex tree-based result using histogram-based
    splits. A failed record has no `data_desc`, so a real dataset's n_samples
    is unknown there: it counts as not binned."""
    if not is_sklearnex_tree(result):
        return False
    max_bins = result.case.get("algorithm", {}).get("estimator_params", {}).get("max_bins", 255)
    n_samples = result.case.get("data", {}).get("generation_kwargs", {}).get("n_samples")
    if n_samples is None:
        n_samples = getattr(result, "data_desc", {}).get("samples")
    return n_samples is not None and max_bins < n_samples


def uses_binned_splits(result: "MethodResult | BenchmarkRecord") -> bool:
    """Random forests and extra trees only: every HistGradientBoosting bins, so it
    needs no left/right split in the plots."""
    return sklearnex_tree_is_binned(result) or is_cuml_random_forest(result)


def is_cuml_random_forest(result: MethodResult) -> bool:
    return (
        result.implementation.library == "cuml"
        and result.case.get("algorithm", {}).get("estimator")
        in _CUML_RANDOM_FOREST_ESTIMATORS
    )


def append_iterations_warning(
    base_res: MethodResult, candidate: MethodResult, warnings: list
):
    # expect .attributes to be in the form:
    # {'n_iter': [...] (values for all the runs), ...}
    base_iterations = base_res.attributes.get("n_iter", [])
    candidate_iterations = candidate.attributes.get("n_iter", [])
    if set(base_iterations) == set(candidate_iterations):
        return

    if set(base_iterations).intersection(set(candidate_iterations)):
        # this is quite permissive, but for now let's do that
        return

    if len(candidate_iterations) == 0:
        warnings.append(
            MatchWarning(
                icon="🔁",
                short_message=f"({base_iterations[0]} vs ?)",
                message="Number iteration of iteration not reported for this variant",
            )
        )
    elif len(base_iterations) == 0:
        warnings.append(
            MatchWarning(
                icon="🔁",
                short_message=f"(? vs {candidate_iterations[0]})",
                message="Number iteration of iteration not reported for the baseline",
            )
        )
    else:
        warnings.append(
            MatchWarning(
                icon="🔁",
                short_message=f"({base_iterations[0]} vs {candidate_iterations[0]})",
                message="Number of iteration differs: this might mean algorithms differ",
            )
        )


def fitted_solver(case: dict, library: str, attributes: dict) -> str | None:
    """The solver the estimator actually used (its fitted `solver_`), rather
    than the requested param, since solvers are often auto-selected."""
    solver_values = attributes.get("solver")
    if solver_values:
        return solver_values[0]
    estimator = case.get("algorithm", {}).get("estimator")
    if library == "sklearnex" and estimator == "Ridge":
        # sklearnex's Ridge never records a fitted `solver_` (unlike
        # stock sklearn), and its oneDAL fit path only ever runs for
        # the requested "auto" solver, solving via oneDAL's "norm_eq"
        # algorithm - the same normal-equations approach sklearn's
        # own "cholesky" solver uses. A `solver` value's presence
        # here would mean sklearnex fell back to stock sklearn for at
        # least one repeat (see `MethodResult.is_sklearnex_fallback`),
        # which does record it - so its absence means every repeat
        # took the oneDAL path.
        return "cholesky"
    return None


def append_solver_warning(
    base_res: MethodResult, candidate: MethodResult, warnings: list
):
    base_solver = fitted_solver(
        base_res.case, base_res.implementation.library, base_res.attributes
    )
    candidate_solver = fitted_solver(
        candidate.case, candidate.implementation.library, candidate.attributes
    )
    if base_solver is None or candidate_solver is None:
        return
    if base_solver != candidate_solver:
        warnings.append(
            MatchWarning(
                icon="🧮",
                short_message=f"({base_solver} vs {candidate_solver})",
                message="Solver differs",
            )
        )


def find_matches(
    base_results: list[MethodResult],
    results_to_match: list[MethodResult],
    match_function,
    match_key=None,
) -> list[Match]:
    # should assert all result in results_to_match match at most one base_results
    if match_key is None:
        match_key = lambda result: result.minimal_match_key
    base_by_minimal_key: dict[str, list[MethodResult]] = {}
    for base_result in base_results:
        base_by_minimal_key.setdefault(match_key(base_result), []).append(base_result)

    # A software env rebuild (e.g. a dependency bump, or re-running only part
    # of the case matrix under a fresh env) can leave two baseline runs for
    # the exact same case under different software hashes. Comparing a
    # candidate against both would be ambiguous, so per case, keep only the
    # most recently benchmarked baseline - never drop a whole software env's
    # results wholesale, since other cases may only have been re-run there.
    for key, candidates in base_by_minimal_key.items():
        if len(candidates) > 1:
            base_by_minimal_key[key] = [max(candidates, key=lambda r: r.timestamp_recorded)]

    matches: list[Match] = []
    for result in results_to_match:
        candidate_matches = []
        for base_result in base_by_minimal_key.get(match_key(result), []):
            match_result = match_function(base_result, result)
            if isinstance(match_result, tuple):
                does_match, warnings = match_result
            else:
                does_match, warnings = bool(match_result), []
            if result.is_sklearnex_fallback:
                # These warnings (histogram-based splits, iteration counts...)
                # explain discrepancies caused by oneDAL's implementation
                # choices. When sklearnex fell back to stock scikit-learn,
                # none of that applies - it's running the same code as the
                # baseline, so the warnings would be misleading noise.
                warnings = []
            if does_match:
                candidate_matches.append(Match(base_result, result, list(warnings)))

        if len(candidate_matches) > 1:
            raise ValueError(
                "A result matched several base results: "
                f"{result.implementation.short_name} {result.method} "
                f"{result.case.get('algorithm', {}).get('estimator', 'unknown')}"
            )
        if candidate_matches:
            matches.append(candidate_matches[0])

    return matches


def date_range(results: list[MethodResult] | list[BenchmarkRecord]) -> dict:
    if not results:
        return {"empty": True}
    start = min(result.timestamp_recorded for result in results)
    end = max(result.timestamp_recorded for result in results)
    records = {
        id(record): record
        for record in (
            result.record if isinstance(result, MethodResult) else result
            for result in results
        )
        if record is not None
    }
    sources = summarize_sources(records.values())
    return {
        "count": len(results),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "sources": sources,
    }
