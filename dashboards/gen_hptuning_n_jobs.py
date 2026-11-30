"""`configs/hptuning_all_models_n_jobs.py`: realistic searches with `n_jobs` set to
the number of logical CPUs of the affinity divided by 1, 2, 4 and 8.

One table per (estimator, dataset): a row per CPU affinity, a column per divisor,
the wall time of the search in each cell. A first table sums all the searches.
"""

from html import escape
from math import log2
from pathlib import Path

from dashboards import gen_hptuning_scalability as hptuning
from dashboards import gen_hptuning_taskset as taskset
from sklbench.reporting.envs import read_env
from sklbench.reporting.envs import software_build_name
from sklbench.reporting.matching import (
    BenchmarkRecord, matches_source_configs, read_benchmark_records,
)


TITLE = "Hyper-parameter search with fewer workers than CPUs"
SOURCE_CONFIGS = ["configs/hptuning_all_models_n_jobs.py"]
SOURCE_ENVS = ["sklearn-pypi"]

DIVISORS = [1, 2, 4, 8]
# Cells get their full color when the search is this many times slower or faster
# than with one worker per logical CPU.
FULL_COLOR_RATIO = 2
SLOWER_RGB = "247, 147, 30"
FASTER_RGB = "41, 171, 226"

ABOUT_HTML = """<section class="panel">
  <p>A search run with <code><dfn>n_jobs</dfn>=-1</code> starts one <dfn>worker process</dfn> per
  <dfn>logical CPU</dfn>. On a large server that is hundreds of workers, two per
  <dfn>physical core</dfn> with <dfn>SMT</dfn>. This dashboard checks whether fewer workers would
  be faster: it runs realistic searches (128 to 512 <dfn>candidates</dfn>, 3 or 5 folds, full
  datasets) with <code>n_jobs</code> set to the number of logical CPUs, then to a half, a
  quarter and an eighth of it.</p>
  <p>On the benchmarked cases:</p>
  <ul>
    {findings}
  </ul>
  <details class="about-section">
    <summary>How to read</summary>
    <p>There is one table per (estimator, dataset) pair, after a first table that sums all
    the searches. A row is a <dfn>CPU affinity</dfn>: the search only sees these logical CPUs
    (the lowest core ids first, with both SMT siblings of each core). A column is the
    <code>n_jobs</code> of the search, as a fraction of the logical CPUs of the row.</p>
    <p>A cell gives the wall time of the search (median of 2 runs), its
    time relative to the first column, and its <code>n_jobs</code>. Orange cells are slower
    than one worker per logical CPU, blue cells are faster, and the color is full at 2x.
    Hover a cell for the time of each run and the <dfn>CPU load</dfn>.</p>
    <p>With fewer workers than logical CPUs, <dfn term="joblib">joblib</dfn> gives each worker
    <code>n_cpus // n_jobs</code> <dfn>OpenMP threads</dfn> and <dfn term="blas">BLAS</dfn>
    threads. So the other columns also give 2, 4 and 8 threads to each
    HistGradientBoosting fit and to the BLAS calls of the linear models. Random forests
    and extra-trees get the same number of threads through their own
    <code>n_jobs</code>: this is what <code>n_jobs=-1</code> will give them in a worker
    with the next joblib release
    (<a href="https://github.com/joblib/joblib/pull/1825">joblib#1825</a>), while
    joblib 1.6.0 starts one thread per logical CPU.</p>
  </details>
</section>"""

FINDINGS = [
    "For <b>HistGradientBoosting</b> and the <b>linear models</b>, one worker per logical "
    "CPU is the fastest setting, or within 15% of it, for every search, machine and "
    "affinity. The extra threads of each worker don't make up for the missing workers.",
    "Fewer workers cost the least on the <b>Xeon</b> server: summed over these searches, "
    "half as many workers is 15% to 21% slower and a quarter 1.5x to 1.8x slower. On the "
    "four <b>EPYC</b> and <b>Graviton4</b> VMs (16 and 64 cores), it is 1.3x to 1.6x "
    "slower and 2.1x to 2.8x slower.",
    "For <b>random forests</b> and <b>extra-trees</b> on these VMs, the number of workers "
    "matters less, as their threads replace the workers: the three random forest "
    "searches stay within 20% of one worker per logical CPU, and extra-trees are 7% to "
    "21% slower with half the workers.",
    "On the whole Xeon server (344 logical CPUs), <b>random forests</b> and "
    "<b>extra-trees</b> are faster with fewer workers: summed over their five searches, "
    "17% faster with half the workers and 23% faster with a quarter. On one socket or "
    "on 43 cores, the gain is 6% at most.",
    "<b>LogisticRegression</b> on letters (26 classes) is the worst case: 1.7x to 2.3x "
    "slower with half the workers, 3.3x to 6.7x slower with a quarter.",
    "<b>Ridge</b> on medical_charges_nominal (163,065 rows) is the only linear model "
    "search that gets more than 5% faster with fewer workers, and only on the whole Xeon "
    "server: 10% faster with half the workers, 15% faster with a quarter.",
]


def _point(record: BenchmarkRecord) -> tuple[int, int]:
    """(logical CPUs of the affinity, divisor of `n_jobs`)."""
    n_cpus = taskset._mask_size(record)
    n_jobs = hptuning._n_jobs(record)
    divisor = next((d for d in DIVISORS if max(n_cpus // d, 1) == n_jobs), 0)
    return n_cpus, divisor


def _format_seconds(seconds: float) -> str:
    if seconds < 100:
        return f"{seconds:.1f} s"
    return f"{seconds / 60:.1f} min"


def _cell_style(ratio: float) -> str:
    strength = min(abs(log2(ratio)) / log2(FULL_COLOR_RATIO), 1)
    rgb = SLOWER_RGB if ratio > 1 else FASTER_RGB
    return f"background: rgba({rgb}, {0.6 * strength:.2f})"


def _record_tooltip(record: BenchmarkRecord) -> str:
    n_cpus, _ = _point(record)
    n_jobs = hptuning._n_jobs(record)
    parts = [
        f"{hptuning._n_candidates(record)} candidates x {hptuning._n_splits(record)} folds",
        f"{n_jobs} workers, {max(n_cpus // n_jobs, 1)} OpenMP/BLAS thread(s) each",
        "runs: " + ", ".join(
            _format_seconds(run["duration_s"]) for run in record.runs if "duration_s" in run
        ),
    ]
    cpu_load = taskset._mask_load_percent(record)
    if cpu_load is not None:
        parts.append(f"CPU load of the affinity: {cpu_load:.0f}%")
    memory = hptuning._memory_percent_max(record)
    if memory is not None:
        parts.append(f"max memory: {memory:.0f}%")
    return "\n".join(parts)


def _table_html(cells: dict[tuple[int, int], tuple[float, str]], n_machine_cpus: int) -> str:
    """`cells` maps (logical CPUs, divisor) to (seconds, tooltip)."""
    header = "".join(
        f"<th>n_cpus{'' if divisor == 1 else f' / {divisor}'}</th>" for divisor in DIVISORS
    )
    rows = []
    for n_cpus in sorted({n_cpus for n_cpus, _ in cells}, reverse=True):
        label = f"{n_cpus} CPUs"
        if n_cpus == n_machine_cpus:
            label += "<br><span>whole machine</span>"
        tds = []
        baseline = cells.get((n_cpus, 1))
        for divisor in DIVISORS:
            cell = cells.get((n_cpus, divisor))
            if cell is None:
                tds.append("<td></td>")
                continue
            seconds, tooltip = cell
            detail = f"n_jobs={max(n_cpus // divisor, 1)}"
            style = ""
            if baseline is not None and divisor != 1:
                ratio = seconds / baseline[0]
                detail = f"{ratio:.2f}x<br>{detail}"
                style = f' style="{_cell_style(ratio)}"'
            tds.append(
                f'<td{style} title="{escape(tooltip)}">{_format_seconds(seconds)}'
                f"<br><span>{detail}</span></td>"
            )
        rows.append(f"<tr><th>{label}</th>{''.join(tds)}</tr>")
    return (
        '<table class="n-jobs-table"><thead><tr><th>Affinity \\ n_jobs</th>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _n_machine_cpus(record: BenchmarkRecord) -> int:
    return read_env("hardware", record.hardware_hash)["CPU"]["logical_cpus"]


def _row_cells(row_records: list[BenchmarkRecord]) -> dict[tuple[int, int], tuple[float, str]]:
    return {
        _point(record): (duration, _record_tooltip(record))
        for record in row_records
        if (duration := hptuning._duration_s(record)) is not None
    }


def _row_cell_html(row_key: tuple, row_records: list[BenchmarkRecord]) -> str:
    cells = _row_cells(row_records)
    if not cells:
        return ""
    title = escape(hptuning._row_title(row_key))
    record = row_records[0]
    subtitle = hptuning._row_subtitle_html(row_key, row_records) + (
        f'<div class="plot-subtitle">{hptuning._n_candidates(record)} candidates x '
        f"{hptuning._n_splits(record)} folds</div>"
    )
    table = _table_html(cells, _n_machine_cpus(record))
    return f'<section class="plot-cell"><h3>{title}</h3>{subtitle}{table}</section>'


def total_seconds(records: list[BenchmarkRecord]) -> dict[tuple[int, int], float]:
    """Summed search times per point, for the points every search has."""
    by_point: dict[tuple[int, int], dict[tuple, float]] = {}
    for record in records:
        duration = hptuning._duration_s(record)
        if duration is not None:
            by_point.setdefault(_point(record), {})[hptuning._row_key(record)] = duration
    n_rows = max((len(durations) for durations in by_point.values()), default=0)
    return {
        point: sum(durations.values())
        for point, durations in by_point.items()
        if len(durations) == n_rows
    }


def _summary_html(hw_records: list[BenchmarkRecord]) -> str:
    totals = total_seconds(hw_records)
    if not totals:
        return ""
    n_searches = len({hptuning._row_key(record) for record in hw_records if record.runs})
    cells = {point: (seconds, f"sum of {n_searches} searches") for point, seconds in totals.items()}
    table = _table_html(cells, _n_machine_cpus(hw_records[0]))
    return (
        '<section class="plot-cell"><h3>All searches</h3>'
        f'<div class="plot-subtitle">Sum of the wall times of the {n_searches} searches below</div>'
        f"{table}</section>"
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
            and software_build_name(record.software_hash) in SOURCE_ENVS
            and _is_current(record)
        ],
        sweep_point=_point,
    )


def generate(output_dir: Path) -> None:
    about_html = ABOUT_HTML.format(findings="\n    ".join(f"<li>{f}</li>" for f in FINDINGS))
    html = hptuning.render_dashboard(
        TITLE, about_html, read_records(), _row_cell_html, summary_html=_summary_html
    )
    output = output_dir / "hptuning_n_jobs.html"
    output.write_text(html)
    print(f"Dashboard written to {output}")
