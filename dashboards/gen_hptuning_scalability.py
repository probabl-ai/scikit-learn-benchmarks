"""Outer-parallelism scalability of `configs/hptuning.py`'s hyper-parameter
searches.

One small multiple per (estimator, dataset): seconds per fit vs. the search's
outer `n_jobs`, one line per environment (see `ENV_COLORS`), marker size from
the mean CPU utilization in the record's `system_telemetry`.

Each search fits `K` candidates on `n_jobs` splits, so the number of fits
grows with `n_jobs` but each fit is the same: seconds per fit (`duration_s`
divided by the fits the search ran, see `_seconds_per_fit`) is comparable
across `n_jobs` and machines.

`duration_s` isn't a column `read_all_results()` understands, so this reads
raw `BenchmarkRecord`s, like `gen_hgb_scalability_breakdown.py`.
`system_telemetry` isn't parsed into `BenchmarkRecord`, so it's read straight
from `record.record_path`.
"""
from html import escape
import json
from pathlib import Path
from statistics import mean, median

from dashboards import HARDWARE_NAMES
from sklbench.reporting.envs import read_env, software_build_name, summarize_software_env
from sklbench.reporting.html import (
    BASE_TEMPLATE,
    DATE_RANGE_TEMPLATE,
    SOFTWARE_TEMPLATE,
    format_duration_ms,
    render_hardware_tabs,
    render_software_tabs,
    scaling_line_plot_html,
    variant_color_map,
)
from sklbench.reporting.matching import (
    BenchmarkRecord, Implementation, date_range, matches_source_configs,
    read_benchmark_records,
)


SOURCE_ENVS = ["sklearn-cf-default"]
# The `intel` pixi env is sklearn patched with sklearnex; plots name the library.
ENV_LABELS = {"intel": "sklearnex"}
# The two variants of the experiment, see ABOUT_HTML.
RC_ENV = "1.10.0rc1 with the GIL, loky"
THREADS_ENV = "free-threaded, threads (lock-free attempt)"
ENV_ORDER = [RC_ENV, THREADS_ENV]
ENV_COLORS = variant_color_map(ENV_ORDER)

ESTIMATOR_ORDER = [
    "Ridge",
    "LogisticRegression",
    "RandomForestRegressor",
    "RandomForestClassifier",
    "ExtraTreesRegressor",
    "ExtraTreesClassifier",
    "HistGradientBoostingRegressor",
    "HistGradientBoostingClassifier",
]

DURATION_METRIC = "s / fit"
CPU_METRIC = "CPU utilization (%)"


# Page header and index page label.
TITLE = "Hyper-parameter search outer-parallelism scalability"
SOURCE_CONFIGS = ["configs/hptuning.py", "configs/hptuning_threading.py"]
SOURCE_CONFIG_OVERRIDES = {
    "configs/hptuning_threading.py": {"envs": ["sklearn-dev-freethreading"]},
}

ABOUT_HTML = """<section class="panel">
  <p>This page is an experiment: on free-threaded Python, can a
  hyper-parameter search use <dfn>threads</dfn> as outer workers instead of
  <dfn>worker processes</dfn>? It runs the same searches in two ways:</p>
  <ul>
    <li><b>1.10.0rc1 with the GIL, loky</b> is the baseline: scikit-learn
    1.10.0rc1 from <dfn>PyPI</dfn> on Python 3.14.10 with the GIL, and the outer
    <code><dfn>n_jobs</dfn></code> on <dfn term="joblib">joblib</dfn>'s default backend
    (<dfn>loky</dfn>), which fits <dfn>candidates</dfn> in separate worker
    processes.</li>
    <li><b>free-threaded, threads (lock-free attempt)</b> runs the outer
    <code>n_jobs</code> with
    <code>joblib.parallel_config(backend="threading")</code> on Python
    3.14.10t. scikit-learn is built from
    <a href="https://github.com/cakedev0/scikit-learn/pull/19">cakedev0/scikit-learn#19</a>
    (commit <code>868bba0a35</code>), which removes the locks that threads
    contend on in the Python parts of a fit. joblib is built from
    <a href="https://github.com/joblib/joblib/pull/1871">joblib#1871</a>
    and threadpoolctl from
    <a href="https://github.com/joblib/threadpoolctl/pull/316">threadpoolctl#316</a>,
    so that each thread worker limits its own BLAS and OpenMP threads and a
    nested <code>n_jobs=-1</code> gets <code>n_logical_cpus // n_jobs</code>
    threads.</li>
  </ul>
  <p>The two lines use the same NumPy 2.5.5, SciPy 1.18.1 and OpenBLAS 0.3.34
  from conda-forge. They differ in the Python build and in the OpenMP runtime
  of scikit-learn (the baseline uses the one bundled in the PyPI wheel). Both
  runtimes wait actively between parallel regions
  (<code>GOMP_SPINCOUNT=300000</code>). On the laptop and the desktop it is
  set explicitly for the thread line, because a recent libgomp sleeps by
  default on hybrid CPUs. The
  points at <code>n_jobs=1</code>, where no outer worker runs, show what these
  differences alone change. scikit-learn 1.10.0rc1, joblib#1871 and
  threadpoolctl#316 were installed over the locked packages, so the software
  tab lists the locked versions of these three packages.</p>
  <p>On the benchmarked cases:</p>
  <ul>
    <li><b>RandomForest</b> and <b>ExtraTrees</b> searches are faster with
    threads at every <code>n_jobs</code> on the laptop and the two 64-core
    VMs: 2x to 3.4x at <code>n_jobs=1</code>, where a forest fits its trees
    on all the cores without the GIL, and 1.1x to 1.3x with one worker per
    core. The desktop shows the same, except with 16 workers where threads
    are 1.1x to 1.2x slower.</li>
    <li><b>HistGradientBoosting</b> with one worker per core takes the same
    time with threads on kddcup09_churn and year_prediction_msd (0.92x to
    1.04x). On ames_housing (1,460 rows), threads are 2x to 2.7x slower with
    64 workers on the two 64-core VMs (5.3 to 5.8 s instead of 2.2 to 2.7 s),
    and 1.1x to 1.2x slower on the laptop and the desktop. At
    <code>n_jobs=1</code>, the two lines are within 0.73x to 1.04x on the
    four machines.</li>
    <li><b>LogisticRegression</b> on amazon_employee_access is 1.1x to 2.1x
    faster with threads at every <code>n_jobs</code>. On susy the two lines
    are the same.</li>
    <li><b>Ridge</b> on year_prediction_msd is where threads lose the most,
    between 4 workers and half the cores: 1.9x slower with 8 workers on the
    laptop and the desktop, 7.8x with 32 workers on the EPYC VM and 10x on
    the Graviton4 VM (156 s instead of 15 s). The fits spend their time in
    multithreaded BLAS products, and OpenBLAS runs the ones of concurrent
    threads of a process one after the other. The gap disappears with one
    worker per core, when each worker has a single BLAS thread. On
    ames_housing, Ridge is 2.2x to 3.5x slower from 32 thread workers on the
    two 64-core VMs (3.3 s instead of 1.1 to 1.5 s with 64 workers).</li>
  </ul>
  <p>The Xeon server tab only has the baseline, up to 344 workers (all its
  logical CPUs, what <code>n_jobs=-1</code> gives). The thread line is not run
  there yet: in separate tests with 43 workers, the RandomForestRegressor
  search on ames_housing takes about 30 s with threads and 4 s with loky. The
  Ridge search on susy with 344 workers exceeded the 600 s limit of a case and
  has no point.</p>
  <details class="about-section">
    <summary>How to read</summary>
    <p>Each search fits 8 fixed candidates, each on <code>n_jobs</code> random
    80/20 <dfn>CV splits</dfn>. So every outer worker has 8 fits to do at
    every <code>n_jobs</code>, and each fit is the same on every machine (same
    data size and number of trees).</p>
    <p>Inner parallelism depends on the estimator:</p>
    <ul>
      <li>HistGradientBoosting uses <dfn>OpenMP threads</dfn>, Ridge and
      LogisticRegression use <dfn term="blas">BLAS</dfn> threads. joblib limits both to
      <code>n_logical_cpus // n_jobs</code> threads in each worker (process
      or, with joblib#1871, thread).</li>
      <li>RandomForest and ExtraTrees fit their trees in threads with
      <code>n_jobs=-1</code>. For the baseline, joblib does not limit this
      nested call: each worker process starts one thread per core, which can
      lead to <dfn>oversubscription</dfn>.</li>
    </ul>
    <p>There is one tab per machine and one plot per (estimator, dataset)
    pair. The x-axis is the outer <code>n_jobs</code> (log scale), the y-axis
    is the wall time of the search divided by its number of
    <code><dfn>.fit()</dfn></code> calls, with one line per variant. The
    forests have <code>n_jobs=-1</code>, so all the cores are in use at every
    point of their sweep: compare the two lines of a plot more than the shape
    of one. The marker size is the <dfn>CPU load</dfn> (100% means all cores
    busy).</p>
  </details>
</section>"""


def _estimator(record: BenchmarkRecord) -> str:
    return record.case["algorithm"]["estimator"]


def _dataset_name(record: BenchmarkRecord) -> str:
    data = record.case.get("data", {})
    return data.get("dataset") or data.get("source") or "unknown"


def _data_desc_raw(run: dict) -> dict:
    """`data_desc`'s pre-preprocessing shape - subsampled (per
    `hptuning.max_samples`) but not yet through whatever `preprocessing_kind`
    transform the pipeline applies. Older records (from before the runner
    split `data_desc` into `raw`/`fit` - see `sklbench/runners/hptuning.py`)
    stored this same shape flat instead of nested under `"raw"`."""
    desc = run.get("data_desc") or {}
    return desc.get("raw", desc)


def _dataset_shape(record: BenchmarkRecord) -> tuple[int | None, int | None]:
    generation_kwargs = record.case.get("data", {}).get("generation_kwargs")
    if generation_kwargs:
        return generation_kwargs.get("n_samples"), generation_kwargs.get("n_features")
    # Real datasets don't carry shape in the case - `hptuning.max_samples`
    # can subsample them, so read the actual post-subsampling shape off a
    # run's own `data_desc` instead (same for every n_jobs point of a given
    # spec, since `max_samples` doesn't vary with n_jobs).
    for run in record.runs:
        desc = _data_desc_raw(run)
        if desc.get("n_samples") and desc.get("n_features"):
            return desc["n_samples"], desc["n_features"]
    return None, None


def _fit_shape(row_records: list[BenchmarkRecord]) -> tuple[int | None, int | None]:
    """Shape actually seen by `.fit()`, after whatever `preprocessing_kind`
    transform the pipeline applies (e.g. one-hot encoding categorical
    columns expanding `n_features`) - `(None, None)` for records from
    before the runner captured this (see `_data_desc_raw`), or when no run
    in this row has it."""
    for record in row_records:
        for run in record.runs:
            fit = (run.get("data_desc") or {}).get("fit") or {}
            if fit.get("n_samples") and fit.get("n_features"):
                return fit["n_samples"], fit["n_features"]
    return None, None


def _row_key(record: BenchmarkRecord) -> tuple[str, str, int | None, int | None]:
    return (_estimator(record), _dataset_name(record), *_dataset_shape(record))


def _n_jobs(record: BenchmarkRecord) -> int:
    # HPTuning.n_jobs defaults to 1, so a case swept at n_jobs=1 (the
    # baseline point of every sweep) is serialized without this key at all
    # (`BaseCase.json_dict`'s `exclude_defaults=True`) - same reason
    # `_implementation` below falls back for a missing "implementation" key.
    return record.case["hptuning"].get("n_jobs", 1)


def _n_candidates(record: BenchmarkRecord) -> int:
    return len(record.case["hptuning"]["candidates"])


def _n_splits(record: BenchmarkRecord) -> int:
    # Serialized without the key when it equals the model default.
    return record.case["hptuning"].get("n_splits", 3)


def _n_fits(record: BenchmarkRecord) -> int:
    for run in record.runs:
        if "cv_task_times" in run:
            return len(run["cv_task_times"])
    return _n_candidates(record) * _n_splits(record)


def _env(record: BenchmarkRecord) -> str:
    if record.case["hptuning"].get("joblib_backend", "loky") == "threading":
        return THREADS_ENV
    build = software_build_name(record.software_hash)
    sklearn = read_env("software", record.software_hash).get("runtime_imports", {}).get("sklearn", {})
    if build == "sklearn-cf-default" and sklearn.get("version") == "1.10.0rc1":
        return RC_ENV
    return ENV_LABELS.get(build, build)


def _env_sort_key(env: str) -> tuple[int, str]:
    return (ENV_ORDER.index(env) if env in ENV_ORDER else len(ENV_ORDER), env)


def _implementation(record: BenchmarkRecord) -> Implementation:
    # `HPTuningCase.implementation` defaults to plain sklearn - a case whose
    # implementation matches that default is serialized without an
    # "implementation" key at all (`BaseCase.json_dict`'s
    # `exclude_defaults=True`), so `record.case["implementation"]` would
    # KeyError for those - same reason `gen_models_scalability.py` keys its
    # env tabs off `software_build_name` rather than this.
    implementation = record.case.get("implementation") or {}
    return Implementation(
        library=implementation.get("library", "sklearn"),
        device=implementation.get("device"),
        data_library=implementation.get("data_library"),
    )


def _duration_s(record: BenchmarkRecord) -> float | None:
    # Median (not mean) across the n_runs repeats, so one stalled repeat
    # (scheduler/thermal noise, not the parallelism behavior under test)
    # doesn't skew the point - same convention as
    # `gen_hgb_scalability_breakdown.py`'s `_phase_breakdown_ms`.
    durations = [run["duration_s"] for run in record.runs if "duration_s" in run]
    return median(durations) if durations else None


def _seconds_per_fit(record: BenchmarkRecord) -> float | None:
    """Mean wall-clock time per `.fit()` call across the whole search:
    `duration_s / n_fits` - i.e. the reciprocal of fits-per-second
    throughput. Decreasing with `n_jobs` means more outer workers are
    letting the machine get through fits faster; flat/rising means they
    aren't (or are actively hurting, e.g. oversubscription against a
    candidate's own inner parallelism)."""
    duration = _duration_s(record)
    if duration is None:
        return None
    return duration / _n_fits(record)


def _cpu_percent_mean(record: BenchmarkRecord) -> float | None:
    if record.record_path is None:
        return None
    raw = json.loads(record.record_path.read_text())
    samples = [
        sample["cpu_percent"]
        for sample in raw.get("system_telemetry", [])
        if sample.get("cpu_percent") is not None
    ]
    return mean(samples) if samples else None


def _memory_percent_max(record: BenchmarkRecord) -> float | None:
    if record.record_path is None:
        return None
    raw = json.loads(record.record_path.read_text())
    samples = [
        sample["memory"]["used_percent"]
        for sample in raw.get("system_telemetry", [])
        if sample.get("memory", {}).get("used_percent") is not None
    ]
    return max(samples) if samples else None


def _hover_extra(record: BenchmarkRecord, cpu_percent_fn=_cpu_percent_mean) -> str:
    parts = [f"fits: {_n_candidates(record)} candidates x {_n_splits(record)} splits"]
    duration = _duration_s(record)
    if duration is not None:
        parts.append(f"wall time: {format_duration_ms(duration * 1000)}")
    cpu_percent = cpu_percent_fn(record)
    if cpu_percent is not None:
        parts.append(f"CPU load: {cpu_percent:.0f}%")
    memory_percent = _memory_percent_max(record)
    if memory_percent is not None:
        parts.append(f"max memory: {memory_percent:.0f}%")
    if record.failed_case is not None:
        # A record can carry both partial `runs` and a `failed_case` (e.g.
        # 1 of 3 repeats completed before the orchestrator's time limit hit)
        # - `_failed_cases_html` only surfaces records with *no* usable
        # data, so a partial one like this still gets plotted normally and
        # needs its own flag here instead, since its point is a noisier,
        # single-repeat (or otherwise incomplete) median rather than the
        # usual n_runs one.
        parts.append("timed out (incomplete run)")
    return "<br>".join(parts)


def _dedup_latest(records: list[BenchmarkRecord], sweep_point=_n_jobs) -> list[BenchmarkRecord]:
    """Keep only the latest-timestamp record per (hardware, software, row,
    sweep point) - `read_benchmark_records()` returns every historical run
    (including ones from a config shape that's since changed, e.g. this
    config's outer-`n_jobs` sweep or its RF/ET `n_jobs` used to be
    different), so without this a rerun would leave two points at the same
    x position for the same small multiple."""
    latest: dict[tuple, BenchmarkRecord] = {}
    for record in records:
        key = (record.hardware_hash, record.software_hash, _row_key(record), sweep_point(record))
        current = latest.get(key)
        if current is None or record.timestamp_recorded > current.timestamp_recorded:
            latest[key] = record
    return list(latest.values())


def _params_line(record: BenchmarkRecord) -> str:
    params = record.case.get("algorithm", {}).get("estimator_params", {})
    if not params:
        return "Params: (defaults)"
    formatted = ", ".join(f"{key}={value}" for key, value in sorted(params.items()))
    return f"Params: {formatted}"


def _row_title(row_key: tuple) -> str:
    estimator, dataset, _, _ = row_key
    return f"{estimator} / {dataset}"


def _shape_line(row_key: tuple, row_records: list[BenchmarkRecord]) -> str:
    _, _, n_samples, n_features = row_key
    if not n_samples or not n_features:
        return "Shape: unknown"
    line = f"Shape: {n_samples:,} x {n_features}"
    preprocessing_kind = row_records[0].case.get("data", {}).get("preprocessing_kind")
    # Measured on the best candidate's fitted preprocessor, so a tuned
    # encoder param (e.g. `min_frequency`) makes it candidate-dependent.
    _, fit_n_features = _fit_shape(row_records)
    if preprocessing_kind and fit_n_features:
        line += f" (→ x {fit_n_features:,} after pre-processing)"
    return line


def _row_subtitle_html(row_key: tuple, row_records: list[BenchmarkRecord]) -> str:
    return "".join(
        f'<div class="plot-subtitle">{escape(line)}</div>'
        for line in (_shape_line(row_key, row_records), _params_line(row_records[0]))
    )


def _env_series(
    row_records: list[BenchmarkRecord], point_fn
) -> dict[str, list[tuple[float, float, str, float | None]]]:
    """`point_fn(record) -> float | None` per env, keyed by env label - one
    line per environment on the same plot (`ENV_COLORS` keeps a build's color
    consistent across cells) rather than a separate plot per environment.
    Each point's marker is additionally sized by mean CPU utilization (see
    `scaling_line_plot_html`'s 4th point element) - a visual signal for
    "busy but inefficient" (e.g. HGB's own thread pool colliding with
    concurrent outer candidates) alongside the exact number already in
    `_hover_extra`'s hover text."""
    series = {}
    for env in sorted({_env(record) for record in row_records}, key=_env_sort_key):
        env_records = sorted(
            (record for record in row_records if _env(record) == env), key=_n_jobs
        )
        points = [
            (_n_jobs(record), value, _hover_extra(record), _cpu_percent_mean(record))
            for record in env_records
            if (value := point_fn(record)) is not None
        ]
        if points:
            series[env] = points
    return series


def _row_cell_html(row_key: tuple, row_records: list[BenchmarkRecord]) -> str:
    duration_series = _env_series(row_records, _seconds_per_fit)
    if not duration_series:
        return ""

    plot = scaling_line_plot_html(
        duration_series,
        colors=ENV_COLORS,
        x_title="outer n_jobs",
        y_title=DURATION_METRIC,
        y_unit="s",
        x_log=True,
        # Marker size ~ mean CPU utilization (%) - see `_env_series`.
        size_domain=(0, 100),
    )
    title = escape(_row_title(row_key))
    subtitle = _row_subtitle_html(row_key, row_records)
    return f'<section class="plot-cell"><h3>{title}</h3>{subtitle}{plot}</section>'


def _software_tabs_html(hw_records: list[BenchmarkRecord]) -> str:
    cards = []
    for env in sorted({_env(record) for record in hw_records}, key=_env_sort_key):
        record = next(r for r in hw_records if _env(r) == env)
        summary = summarize_software_env(
            read_env("software", record.software_hash),
            _implementation(record),
            software_hash=record.software_hash,
        )
        summary["name"] = env
        cards.append(SOFTWARE_TEMPLATE.render(**summary))
    return render_software_tabs(cards)


def _failure_reason(record: BenchmarkRecord) -> str:
    logs = (record.failed_case or {}).get("logs", {}) or {}
    stderr_lines = str(logs.get("stderr", "")).strip().splitlines()
    if stderr_lines:
        return stderr_lines[-1]
    return_code = (record.failed_case or {}).get("return_code")
    return f"return code {return_code}" if return_code is not None else "failed"


def _failed_cases_html(hw_records: list[BenchmarkRecord]) -> str:
    # `_dedup_latest` already keeps only each (row, n_jobs)'s latest attempt,
    # so a still-listed failure here means the most recent run of that case
    # never produced timing data - not just some earlier retry that a later
    # success superseded.
    failed = [
        record for record in hw_records if record.failed_case is not None and not record.runs
    ]
    if not failed:
        return ""
    items = "".join(
        f"<li>{escape(_estimator(record))} / {escape(_dataset_name(record))} "
        f"(n_jobs={_n_jobs(record)}, {escape(_env(record))}): "
        f"{escape(_failure_reason(record))}</li>"
        for record in sorted(
            failed, key=lambda record: (_estimator(record), _dataset_name(record), _n_jobs(record))
        )
    )
    return f'<section class="panel"><h3>Failed cases</h3><ul class="compact">{items}</ul></section>'


def _row_sort_key(row_key: tuple) -> tuple:
    estimator, dataset, n_samples, n_features = row_key
    order = ESTIMATOR_ORDER.index(estimator) if estimator in ESTIMATOR_ORDER else len(ESTIMATOR_ORDER)
    return (order, dataset, n_samples or 0, n_features or 0)


def render_hardware_page(
    records: list[BenchmarkRecord], hardware_hash: str, row_cell_html=_row_cell_html
) -> str | None:
    hw_records = [record for record in records if record.hardware_hash == hardware_hash]
    if not hw_records:
        return None

    sections = [
        f'<div class="page-row">{DATE_RANGE_TEMPLATE.render(**date_range(hw_records))}</div>',
        f'<div class="page-row">{_software_tabs_html(hw_records)}</div>',
    ]
    failed_html = _failed_cases_html(hw_records)
    if failed_html:
        sections.append(f'<div class="page-row">{failed_html}</div>')

    by_row: dict[tuple, list[BenchmarkRecord]] = {}
    for record in hw_records:
        if record.runs:
            by_row.setdefault(_row_key(record), []).append(record)

    cells = [
        cell_html
        for row_key in sorted(by_row, key=_row_sort_key)
        if (cell_html := row_cell_html(row_key, by_row[row_key]))
    ]
    if cells:
        grid = (
            '<section class="plot-grid" '
            'style="grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));">'
            + "".join(cells)
            + "</section>"
        )
        sections.append(f'<div class="page-row">{grid}</div>')

    return "".join(sections)


def read_records() -> list[BenchmarkRecord]:
    """Latest records of the current design: records from before the
    fixed-candidates rewrite (no `candidates` key) aren't comparable."""
    return _dedup_latest([
        record
        for record in read_benchmark_records()
        if matches_source_configs(record.case, SOURCE_CONFIGS)
        and "candidates" in record.case.get("hptuning", {})
    ])


def render_dashboard(
    title: str, about_html: str, records: list[BenchmarkRecord], row_cell_html=_row_cell_html
) -> str:
    hardware_hashes = sorted(
        {record.hardware_hash for record in records},
        key=lambda hardware_hash: (
            list(HARDWARE_NAMES).index(hardware_hash)
            if hardware_hash in HARDWARE_NAMES
            else len(HARDWARE_NAMES),
            HARDWARE_NAMES.get(hardware_hash, hardware_hash),
        ),
    )
    hardware_pages = [
        (
            HARDWARE_NAMES.get(hardware_hash, hardware_hash),
            render_hardware_page(records, hardware_hash, row_cell_html),
        )
        for hardware_hash in hardware_hashes
    ]
    return BASE_TEMPLATE.render(
        title=title,
        rows=[about_html, render_hardware_tabs(hardware_pages)],
    )


def generate(output_dir: Path) -> None:
    html = render_dashboard(TITLE, ABOUT_HTML, read_records())
    output = output_dir / "hptuning_scalability.html"
    output.write_text(html)
    print(f"Dashboard written to {output}")
