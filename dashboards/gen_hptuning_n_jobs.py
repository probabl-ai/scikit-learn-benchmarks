"""`configs/hptuning_all_models_n_jobs.py`: realistic searches with `n_jobs` set to
twice the physical cores of the affinity, then to 1, 1/2 and 1/4 of them.

One table per (estimator, dataset), after tables that sum the searches: a row per
(machine, CPU affinity), a column per `n_jobs`, grouped by BLAS variant, the wall
time of the search in each cell.
"""

from html import escape
from pathlib import Path

from dashboards import HARDWARE_NAMES
from dashboards import gen_hptuning_scalability as hptuning
from dashboards import gen_hptuning_taskset as taskset
from sklbench.reporting.envs import read_env, software_build_name
from sklbench.reporting.html import BASE_TEMPLATE, DATE_RANGE_TEMPLATE
from sklbench.reporting.matching import (
    BenchmarkRecord, date_range, matches_source_configs, read_benchmark_records,
)


TITLE = "Hyper-parameter search with fewer workers than CPUs"
SOURCE_CONFIGS = ["configs/hptuning_all_models_n_jobs.py"]
# Pixi env -> header of its group of columns.
VARIANTS = {
    "sklearn-pypi": "PyPI wheels (OpenBLAS)",
    "sklearn-cf-libgomp-openblas": "conda-forge, OpenBLAS",
    "sklearn-cf-mkl": "conda-forge, MKL",
}
SOURCE_ENVS = list(VARIANTS)

DIVISORS = [1, 2, 4, 8]
# `n_jobs` as a multiple of the physical cores of the affinity -> column header.
COLUMNS = {2: "n_cores * 2", 1: "n_cores", 0.5: "n_cores / 2", 0.25: "n_cores / 4"}
LINEAR_MODELS = ("LogisticRegression", "Ridge")

ABOUT_HTML = """<section class="panel">
  <p>A search run with <code><dfn>n_jobs</dfn>=-1</code> starts one <dfn>worker process</dfn> per
  <dfn>logical CPU</dfn>. On a large server that is hundreds of workers, two per
  <dfn>physical core</dfn> with <dfn>SMT</dfn>. This dashboard checks whether fewer workers would
  be faster: it runs realistic searches (128 to 512 <dfn>candidates</dfn>, 3 or 5 folds, full
  datasets) with <code>n_jobs</code> set to twice the number of physical cores (on machines
  with SMT), then to this number, a half and a quarter of it.</p>
  <p>On the benchmarked cases:</p>
  <ul>
    {findings}
  </ul>
  <details class="about-section">
    <summary>How to read</summary>
    <p>The first tables sum the searches, in minutes. Then there is one table per
    (estimator, dataset) pair, in seconds. A cell is the wall time of the search (median of
    2 runs). Hover it for the time of each run and the <dfn>CPU load</dfn>.</p>
    <p>A row is a machine, or a <dfn>CPU affinity</dfn> on the Xeon server: the search only
    sees these physical cores (the lowest core ids first, with both SMT siblings of each
    core). A column is the <code>n_jobs</code> of the search, where <code>n_cores</code> is
    the number of physical cores of the row. <code>n_cores * 2</code> is what
    <code>n_jobs=-1</code> gives on a machine with SMT, and is empty on the others.</p>
    <p>The columns are grouped by <dfn term="blas">BLAS</dfn> library: the PyPI wheels
    (OpenBLAS 0.3.31 in scipy 1.18.1), and for the linear models on some machines, the
    conda-forge packages with OpenBLAS 0.3.34 and with MKL 2026.1.</p>
    <p>With fewer workers than logical CPUs, <dfn term="joblib">joblib</dfn> gives each worker
    <code>n_cpus // n_jobs</code> <dfn>OpenMP threads</dfn> and BLAS threads. So the columns
    after the first one give more threads to each HistGradientBoosting fit and to the BLAS
    calls of the linear models. Random forests and extra-trees get the same number of
    threads through their own <code>n_jobs</code>: this is what <code>n_jobs=-1</code> will
    give them in a worker with the next joblib release
    (<a href="https://github.com/joblib/joblib/pull/1825">joblib#1825</a>), while
    joblib 1.6.0 starts one thread per logical CPU.</p>
  </details>
</section>"""

FINDINGS = [
    "With the PyPI wheels, one worker per logical CPU is the fastest setting, or within "
    "15% of it, for <b>HistGradientBoosting</b> and the <b>linear models</b>, for every "
    "search and machine. The extra threads of each worker don't make up for the missing "
    "workers.",
    "Fewer workers cost the least on the <b>Xeon</b> server: summed over these searches, "
    "half as many workers is 15% to 21% slower and a quarter 1.5x to 1.8x slower. On the "
    "four <b>EPYC</b> and <b>Graviton4</b> VMs (16 and 64 cores), it is 1.3x to 1.6x "
    "slower and 2.1x to 2.8x slower.",
    "For the <b>linear models</b>, this cost comes mostly from the <b>OpenBLAS</b> of the "
    "PyPI wheels. On the Xeon server with <b>MKL</b>, the total time of the six searches "
    "stays within 8% with a half or a quarter as many workers. "
    "<b>LogisticRegression</b> on letters (26 classes) shows it the most: with a quarter "
    "as many workers on the whole Xeon server, 71 s with the PyPI wheels, 37 s with "
    "OpenBLAS 0.3.34 and 24 s with MKL.",
    "For <b>random forests</b> and <b>extra-trees</b> on the VMs, the number of workers "
    "matters less, as their threads replace the workers: the three random forest "
    "searches stay within 20% of one worker per logical CPU, and extra-trees are 7% to "
    "21% slower with half the workers.",
    "On the whole Xeon server (344 logical CPUs), <b>random forests</b> and "
    "<b>extra-trees</b> are faster with fewer workers: summed over their five searches, "
    "17% faster with half the workers and 23% faster with a quarter. On one socket or "
    "on 43 cores, the gain is 6% at most.",
]


def _point(record: BenchmarkRecord) -> tuple[int, int]:
    """(logical CPUs of the affinity, divisor of `n_jobs`)."""
    n_cpus = taskset._mask_size(record)
    n_jobs = hptuning._n_jobs(record)
    divisor = next((d for d in DIVISORS if max(n_cpus // d, 1) == n_jobs), 0)
    return n_cpus, divisor


def _threads_per_core(hardware_hash: str) -> int:
    cpu = read_env("hardware", hardware_hash)["CPU"]
    return cpu["logical_cpus"] // cpu["physical_cores"]


def _row(record: BenchmarkRecord) -> tuple[str, int]:
    """(machine, physical cores of the affinity)."""
    n_cpus, _ = _point(record)
    return record.hardware_hash, n_cpus // _threads_per_core(record.hardware_hash)


def _column(record: BenchmarkRecord) -> float | None:
    """`n_jobs` as a multiple of the physical cores of the affinity."""
    _, divisor = _point(record)
    return _threads_per_core(record.hardware_hash) / divisor if divisor else None


def _variant(record: BenchmarkRecord) -> str:
    return software_build_name(record.software_hash)


def _row_sort_key(row: tuple[str, int]) -> tuple:
    hardware_hash, n_cores = row
    n_machine_cores = read_env("hardware", hardware_hash)["CPU"]["physical_cores"]
    return n_machine_cores, HARDWARE_NAMES.get(hardware_hash, hardware_hash), n_cores


def _row_label_html(row: tuple[str, int], rows: list[tuple[str, int]]) -> str:
    hardware_hash, n_cores = row
    cpu = read_env("hardware", hardware_hash)["CPU"]
    detail = f"{n_cores} cores"
    threads_per_core = _threads_per_core(hardware_hash)
    if threads_per_core > 1:
        detail += f" / {n_cores * threads_per_core} threads"
    several_affinities = sum(other[0] == hardware_hash for other in rows) > 1
    if several_affinities and n_cores == cpu["physical_cores"]:
        detail += ", whole machine"
    name = escape(HARDWARE_NAMES.get(hardware_hash, hardware_hash))
    return f"{name}<br><span>{detail}</span>"


def _record_tooltip(record: BenchmarkRecord) -> str:
    n_cpus, _ = _point(record)
    n_jobs = hptuning._n_jobs(record)
    parts = [
        f"n_jobs={n_jobs}, {max(n_cpus // n_jobs, 1)} thread(s) per worker",
        "runs: " + ", ".join(
            f"{run['duration_s']:.1f} s" for run in record.runs if "duration_s" in run
        ),
    ]
    cpu_load = taskset._mask_load_percent(record)
    if cpu_load is not None:
        parts.append(f"CPU load of the affinity: {cpu_load:.0f}%")
    memory = hptuning._memory_percent_max(record)
    if memory is not None:
        parts.append(f"max memory: {memory:.0f}%")
    return "\n".join(parts)


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.1f}" if seconds < 100 else f"{seconds:.0f}"


def _format_minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f}"


def css_class(column_index: int) -> str:
    """Marks the first column of each variant, to draw the group separator."""
    return ' class="group-start"' if column_index == 0 else ""


# (row, variant, column) -> (seconds, tooltip)
Cells = dict[tuple[tuple[str, int], str, float], tuple[float, str]]


def _table_html(cells: Cells, format_time) -> str:
    variants = [v for v in VARIANTS if any(variant == v for _, variant, _ in cells)]
    rows = sorted({row for row, _, _ in cells}, key=_row_sort_key)
    variant_header = "".join(
        f'<th colspan="{len(COLUMNS)}" class="group-start">{escape(VARIANTS[variant])}</th>'
        for variant in variants
    )
    column_header = "".join(
        f'<th{css_class(index)}>{label}</th>'
        for _ in variants
        for index, label in enumerate(COLUMNS.values())
    )
    body = []
    for row in rows:
        tds = []
        for variant in variants:
            for index, column in enumerate(COLUMNS):
                cell = cells.get((row, variant, column))
                if cell is None:
                    tds.append(f"<td{css_class(index)}></td>")
                else:
                    seconds, tooltip = cell
                    tds.append(
                        f'<td{css_class(index)} title="{escape(tooltip)}">'
                        f"{format_time(seconds)}</td>"
                    )
        body.append(f"<tr><th>{_row_label_html(row, rows)}</th>{''.join(tds)}</tr>")
    return (
        '<table class="n-jobs-table"><thead>'
        f'<tr><th rowspan="2">Machine \\ n_jobs</th>{variant_header}</tr>'
        f"<tr>{column_header}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _section_html(title: str, subtitles: list[str], table_html: str) -> str:
    subtitle_html = "".join(f'<div class="plot-subtitle">{line}</div>' for line in subtitles)
    return (
        f'<div class="page-row"><section class="plot-cell"><h3>{escape(title)}</h3>'
        f"{subtitle_html}{table_html}</section></div>"
    )


def total_seconds(records: list[BenchmarkRecord]) -> dict[tuple, float]:
    """Summed search times per (row, variant, column), where every search of
    `records` was run."""
    by_cell: dict[tuple, dict[tuple, float]] = {}
    searches = set()
    for record in records:
        duration = hptuning._duration_s(record)
        column = _column(record)
        if duration is None or column not in COLUMNS:
            continue
        search = hptuning._row_key(record)
        searches.add(search)
        by_cell.setdefault((_row(record), _variant(record), column), {})[search] = duration
    return {
        cell: sum(durations.values())
        for cell, durations in by_cell.items()
        if len(durations) == len(searches)
    }


def _summary_html(title: str, records: list[BenchmarkRecord]) -> str:
    totals = total_seconds(records)
    if not totals:
        return ""
    n_searches = len({hptuning._row_key(record) for record in records if record.runs})
    cells = {cell: (seconds, f"{seconds:.0f} s") for cell, seconds in totals.items()}
    subtitle = f"Sum of the wall times of the {n_searches} searches, in minutes"
    return _section_html(title, [subtitle], _table_html(cells, _format_minutes))


def _search_html(row_key: tuple, search_records: list[BenchmarkRecord]) -> str:
    cells = {
        (_row(record), _variant(record), column): (duration, _record_tooltip(record))
        for record in search_records
        if (duration := hptuning._duration_s(record)) is not None
        and (column := _column(record)) in COLUMNS
    }
    if not cells:
        return ""
    record = search_records[0]
    subtitles = [
        escape(hptuning._shape_line(row_key, search_records)),
        f"{hptuning._n_candidates(record)} candidates x {hptuning._n_splits(record)} folds, "
        "wall time in seconds",
    ]
    return _section_html(
        hptuning._row_title(row_key), subtitles, _table_html(cells, _format_seconds)
    )


def _is_current(record: BenchmarkRecord) -> bool:
    """Forests were first run with other thread counts: those records are another
    benchmark."""
    algorithm = record.case["algorithm"]
    if not algorithm["estimator"].startswith(("RandomForest", "ExtraTrees")):
        return True
    n_cpus, _ = _point(record)
    nested_n_jobs = max(n_cpus // hptuning._n_jobs(record), 1)
    return algorithm.get("estimator_params", {}).get("n_jobs") == nested_n_jobs


def read_records() -> list[BenchmarkRecord]:
    return hptuning._dedup_latest(
        [
            record
            for record in read_benchmark_records()
            if matches_source_configs(record.case, SOURCE_CONFIGS)
            and _variant(record) in VARIANTS
            and _is_current(record)
        ],
        sweep_point=_point,
    )


def render_dashboard(records: list[BenchmarkRecord]) -> str:
    about_html = ABOUT_HTML.format(findings="\n    ".join(f"<li>{f}</li>" for f in FINDINGS))
    sections = [
        about_html,
        f'<div class="page-row">{DATE_RANGE_TEMPLATE.render(**date_range(records))}</div>',
        f'<div class="page-row">{hptuning._software_tabs_html(records)}</div>',
    ]
    failed_html = hptuning._failed_cases_html(records)
    if failed_html:
        sections.append(f'<div class="page-row">{failed_html}</div>')

    sections.append(_summary_html("All searches", records))
    linear_records = [
        record for record in records if hptuning._estimator(record) in LINEAR_MODELS
    ]
    sections.append(_summary_html("Linear models", linear_records))

    by_search: dict[tuple, list[BenchmarkRecord]] = {}
    for record in records:
        if record.runs:
            by_search.setdefault(hptuning._row_key(record), []).append(record)
    for row_key in sorted(by_search, key=hptuning._row_sort_key):
        sections.append(_search_html(row_key, by_search[row_key]))
    return BASE_TEMPLATE.render(title=TITLE, rows=[section for section in sections if section])


def generate(output_dir: Path) -> None:
    output = output_dir / "hptuning_n_jobs.html"
    output.write_text(render_dashboard(read_records()))
    print(f"Dashboard written to {output}")
