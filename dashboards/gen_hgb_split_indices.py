"""Speed-up of each phase of HistGradientBoosting's fit with
https://github.com/scikit-learn/scikit-learn/pull/35777, against the commit of `main`
it is based on.

`scripts/run_hgb_split_indices_ab.sh` runs each case several times per build,
alternating the builds: there is one record per case, build and round. The times are
medians over the repeats of all the rounds, and the spread of a speed-up is its range
over the rounds.
"""

from dataclasses import dataclass, replace
from html import escape
import math
from pathlib import Path

from dashboards import HARDWARE_NAMES
from dashboards.gen_hgb_scalability_breakdown import (
    PHASE_LABELS,
    _phase_breakdown_ms,
    _workload_name,
    _workload_size,
    _workload_subtitle,
)
from sklbench.reporting.envs import read_env, summarize_hardware_env, summarize_software_env
from sklbench.reporting.html import (
    BASE_TEMPLATE,
    DATE_RANGE_TEMPLATE,
    HARDWARE_TEMPLATE,
    SOFTWARE_TEMPLATE,
    format_duration_ms,
    render_hardware_tabs,
    render_software_tabs,
)
from sklbench.reporting.matching import (
    BenchmarkRecord,
    date_range,
    matches_source_configs,
    read_benchmark_records,
)
from sklbench.reporting.scripts import script_url
from sklbench.reporting.utils import groupby, stable_json


TITLE = "HistGradientBoosting: branch-free split_indices (scikit-learn#35777)"
SOURCE_CONFIGS = ["configs/hgb_split_indices.py"]
SOURCE_ENVS = ["sklearn-dev"]

BASE, PR = "main", "PR"
BUILDS = {
    "085bb5589030d3107993b06bb3256f265d53beba": BASE,
    "b4175770167c4d37aa78460acc98eeb1967201fc": PR,
}

THREADS_LABELS = {"1": "1 thread", "default": "default number of threads"}

# "total_ms" is the whole fit in the output of `_phase_breakdown_ms`.
FIT = "total_ms"
APPLY_SPLIT = "apply_split_time"
PHASES = [
    FIT, APPLY_SPLIT, "hist_time", "find_split_time", "bin_fit_time", "bin_transform_time", "other",
]
LABELS = {**PHASE_LABELS, FIT: "whole fit"}

# Phases below this share of the fit on main are grayed out.
MIN_SHARE = 0.02

ABOUT_HTML = """<section class="panel">
  <p><a href="https://github.com/scikit-learn/scikit-learn/pull/35777">scikit-learn#35777</a>
  removes the branches from the loops of <b>HistGradientBoosting</b> that send the samples of a
  node to its left or right child. This dashboard compares it with the commit of
  <code>main</code> it is based on, for each phase of the <dfn>fit</dfn>, on 1
  <dfn term="threads">thread</dfn> and with the default number of threads.</p>
  <details class="about-section">
    <summary>How to read</summary>
    <p>Each cell is a <dfn>speed-up</dfn>: the time on <code>main</code> divided by the time with
    the PR, so above 1x the PR is faster. Only "apply split" runs the code changed by the PR: the
    other phases should stay at 1x, and show the noise of the machine when they don't. The two
    builds alternated over 3 rounds. A cell has no color when its speed-up was above 1x in some
    rounds and below in others, and it is gray when the phase takes less than 2% of the fit (such
    phases are left out of the geometric means). Hover a cell for the times and the range over the
    rounds. A row runs the same script on both builds and on all the machines. By default, scikit-learn uses fewer threads for small workloads, down to 1: the
    machine tabs give the number for each workload.</p>
  </details>
  <details class="about-section">
    <summary>Findings</summary>
    <p>On the benchmarked cases:</p>
    <ul>
      <li>On 1 thread, applying the splits is about twice as fast on all the machines, x86 and
      ARM, and never slower. The gain is smallest on the tiniest datasets.</li>
      <li>The whole fit gains the most when there are few features, as applying the splits is
      then up to a quarter of the fit: 1.1x to 1.2x on 1 thread on L-thin, M-very-thin, covtype
      and susy. With 50 features or more, it gains a few percent at most.</li>
      <li>With several threads, the gain on this phase is smaller: about 1.3x to 1.9x on most
      machines, but only about 1.1x on the <b>high-end server</b>.</li>
      <li>No slowdown of the whole fit stands out from the noise. The default number of threads is
      noisy on the <b>high-end server</b> and on the <b>Core Ultra laptop</b>: the 1.4x on covtype
      and year_prediction_msd on the laptop also shows up in the phases the PR doesn't change, so
      most of it doesn't come from the PR.</li>
      <li>Both builds get the same test metrics in all the cases.</li>
    </ul>
    <p>Background processes of macOS were using a few cores of the <b>Apple M2 laptop</b> during
    its runs. Its speed-ups are stable over the rounds, but its times with several threads are
    probably too long.</p>
  </details>
</section>"""

STYLE = """<style>
.speedup-table { border-collapse: separate; border-spacing: 2px; font-variant-numeric: tabular-nums; }
.speedup-table th { padding: 4px 8px; font-weight: 500; text-align: left; vertical-align: bottom; }
.speedup-table td { padding: 4px 10px; text-align: right; white-space: nowrap; border-radius: 3px; }
.speedup-table small { display: block; color: var(--muted); font-weight: 400; }
.speedup-table .minor { color: var(--muted); background: none; }
.speedup-scroll { overflow-x: auto; }
</style>"""


@dataclass
class Comparison:
    """One workload on one machine with one thread setting, on both builds."""

    records: dict[str, list[BenchmarkRecord]]

    def __post_init__(self):
        self.record = self.records[BASE][0]
        self.name = _workload_name(self.record)
        self.size = _workload_size(self.record)
        self.pooled = {
            build: _phase_breakdown_ms(
                replace(records[0], runs=[run for record in records for run in record.runs])
            )
            for build, records in self.records.items()
        }
        self.rounds = list(
            zip(*(map(_phase_breakdown_ms, self.records[build]) for build in (BASE, PR)), strict=True)
        )

    def speedup(self, phase: str) -> float | None:
        base, pr = (self.pooled[build][phase] for build in (BASE, PR))
        return base / pr if base > 0 and pr > 0 else None

    def spread(self, phase: str) -> tuple[float, float] | None:
        ratios = [b[phase] / p[phase] for b, p in self.rounds if b[phase] > 0 and p[phase] > 0]
        return (min(ratios), max(ratios)) if ratios else None

    def share(self, phase: str) -> float:
        return self.pooled[BASE][phase] / self.pooled[BASE][FIT]

    def n_threads(self) -> int:
        return self.record.runs[0]["attributes"]["tree_n_threads"]

    def same_model(self) -> bool:
        """Whether both builds get the same test metrics for each random state (it changes
        at each repeat)."""
        by_seed = {}
        for records in self.records.values():
            for record in records:
                for run in record.runs:
                    metrics = run["metrics"]["predict"]
                    expected = by_seed.setdefault(stable_json(run["random_state"]), metrics)
                    if any(
                        not math.isclose(metrics[key], expected[key], rel_tol=1e-6)
                        for key in expected
                    ):
                        return False
        return True


def _threads(n: int) -> str:
    return f"{n} thread" + ("s" if n > 1 else "")


def _background(speedup: float) -> str:
    """Blue when the PR is faster, red when it is slower, white at 1x."""
    strength = min(abs(math.log2(speedup)), 1.0)
    color = "42, 120, 214" if speedup > 1 else "227, 73, 72"
    return f"rgba({color}, {0.55 * strength:.2f})"


def _cell(comparison: Comparison | None, phase: str, show_share: bool) -> str:
    speedup = comparison and comparison.speedup(phase)
    if speedup is None:
        return '<td class="minor">-</td>'
    base, pr = (format_duration_ms(comparison.pooled[build][phase]) for build in (BASE, PR))
    low, high = comparison.spread(phase)
    share = comparison.share(phase)
    title = (
        f"{comparison.name}, {LABELS[phase]}: {base} on main, {pr} with the PR. "
        f"{low:.2f}x to {high:.2f}x over the {len(comparison.rounds)} rounds. "
        f"{share:.1%} of the fit on main. {_threads(comparison.n_threads())}."
    )
    detail = base if phase == FIT else f"{share:.0%} of fit"
    detail = f"<small>{detail}</small>" if show_share else ""
    if share < MIN_SHARE:
        style = 'class="minor"'
    elif low <= 1 <= high:
        style = ""
    else:
        style = f'style="background: {_background(speedup)}"'
    return f'<td {style} title="{escape(title)}">{speedup:.2f}x{detail}</td>'


def _geometric_mean(comparisons: list[Comparison], phase: str) -> float:
    logs = [math.log(c.speedup(phase)) for c in comparisons if c.share(phase) >= MIN_SHARE]
    return math.exp(sum(logs) / len(logs)) if logs else math.nan


def _mean_row(columns: list[tuple[list[Comparison], str]]) -> str:
    cells = []
    for comparisons, phase in columns:
        mean = _geometric_mean(comparisons, phase)
        cells.append(
            '<td class="minor">-</td>'
            if math.isnan(mean)
            else f'<td style="background: {_background(mean)}"><b>{mean:.2f}x</b></td>'
        )
    return f"<tr><th>geometric mean</th>{''.join(cells)}</tr>"


def _table(header: list[str], rows: list[str]) -> str:
    head = "".join(f"<th>{cell}</th>" for cell in header)
    return (
        f'<div class="speedup-scroll"><table class="speedup-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _workload_header(comparison: Comparison, details: bool) -> str:
    n_samples, n_features = comparison.size
    small = f"{n_samples:,} x {n_features}"
    if details:
        small += f", {_workload_subtitle(comparison.record)}, {_threads(comparison.n_threads())}"
    url = script_url(comparison.record)
    link = f', <a href="{escape(url)}">script</a>' if url else ""
    return f"<th>{escape(comparison.name)}<small>{escape(small)}{link}</small></th>"


def _sorted(comparisons: list[Comparison]) -> list[Comparison]:
    return sorted(comparisons, key=lambda c: (math.prod(c.size), c.name))


def _overview_page(by_machine: dict[str, dict[str, list[Comparison]]]) -> str:
    """Workloads x machines, for the phase the PR changes and for the whole fit."""
    sections = []
    for phase in (APPLY_SPLIT, FIT):
        for threads, threads_label in THREADS_LABELS.items():
            columns = {machine: by_threads.get(threads, []) for machine, by_threads in by_machine.items()}
            columns = {machine: comparisons for machine, comparisons in columns.items() if comparisons}
            # The machines run the same scripts. The first one is kept for the link: the
            # last one is the Mac, where the runs are not pinned.
            workloads = {}
            for comparison in (c for comparisons in columns.values() for c in comparisons):
                workloads.setdefault(comparison.name, comparison)
            rows = []
            for workload in _sorted(list(workloads.values())):
                cells = (
                    _cell(next((c for c in cs if c.name == workload.name), None), phase, False)
                    for cs in columns.values()
                )
                rows.append(f"<tr>{_workload_header(workload, False)}{''.join(cells)}</tr>")
            rows.append(_mean_row([(cs, phase) for cs in columns.values()]))
            header = ["workload"] + [
                escape(HARDWARE_NAMES.get(machine, machine))
                + (
                    f"<small>up to {_threads(max(c.n_threads() for c in cs))}</small>"
                    if threads == "default"
                    else ""
                )
                for machine, cs in columns.items()
            ]
            sections.append(
                f'<section class="panel"><h2>{LABELS[phase].capitalize()}, {threads_label}</h2>'
                f"{_table(header, rows)}</section>"
            )
    return "".join(f'<div class="page-row">{section}</div>' for section in sections)


def _machine_page(machine: str, by_threads: dict[str, list[Comparison]]) -> str:
    comparisons = [c for cs in by_threads.values() for c in cs]
    records = {b: [r for c in comparisons for r in c.records[b]] for b in (BASE, PR)}
    software = [
        SOFTWARE_TEMPLATE.render(
            **{
                **summarize_software_env(
                    read_env("software", records[build][0].software_hash),
                    records[build][0].implementation,
                    software_hash=records[build][0].software_hash,
                ),
                "name": build,
            }
        )
        for build in (BASE, PR)
    ]
    rows = [
        DATE_RANGE_TEMPLATE.render(**date_range(records[BASE] + records[PR])),
        HARDWARE_TEMPLATE.render(summarize_hardware_env(read_env("hardware", machine))),
        render_software_tabs(software),
    ]
    for threads, label in THREADS_LABELS.items():
        cs = _sorted(by_threads.get(threads, []))
        if not cs:
            continue
        body = [
            f"<tr>{_workload_header(c, True)}{''.join(_cell(c, phase, True) for phase in PHASES)}</tr>"
            for c in cs
        ]
        body.append(_mean_row([(cs, phase) for phase in PHASES]))
        header = ["workload"] + [LABELS[phase] for phase in PHASES]
        rows.append(f'<section class="panel"><h2>{label.capitalize()}</h2>{_table(header, body)}</section>')
    return "".join(f'<div class="page-row">{row}</div>' for row in rows)


def _build(record: BenchmarkRecord) -> str | None:
    git = read_env("software", record.software_hash)["runtime_imports"]["sklearn"].get("git", {})
    return BUILDS.get(git.get("commit"))


def load_comparisons() -> dict[str, dict[str, list[Comparison]]]:
    """`{hardware hash: {"1" or "default": comparisons}}`, in the order of `HARDWARE_NAMES`."""
    records = [
        record
        for record in read_benchmark_records()
        if matches_source_configs(record.case, SOURCE_CONFIGS) and record.runs and _build(record)
    ]
    records.sort(key=lambda record: record.timestamp_recorded)
    order = [*HARDWARE_NAMES, *sorted({r.hardware_hash for r in records} - set(HARDWARE_NAMES))]
    by_machine = groupby(records, lambda r: r.hardware_hash)
    result = {}
    for machine in order:
        for threads, group in groupby(
            by_machine.get(machine, []), lambda r: r.case["metadata"]["threads"]
        ).items():
            for workload in groupby(group, _workload_name).values():
                by_build = groupby(workload, _build)
                if len(by_build) == 2:
                    result.setdefault(machine, {}).setdefault(threads, []).append(Comparison(by_build))
    return result


def generate(output_dir: Path) -> None:
    by_machine = load_comparisons()
    pages = [("All machines", _overview_page(by_machine) if by_machine else None)] + [
        (HARDWARE_NAMES.get(machine, machine), _machine_page(machine, by_threads))
        for machine, by_threads in by_machine.items()
    ]
    different = [
        f"{c.name} on {HARDWARE_NAMES.get(machine, machine)} ({THREADS_LABELS[threads]})"
        for machine, by_threads in by_machine.items()
        for threads, cs in by_threads.items()
        for c in cs
        if not c.same_model()
    ]
    warning = (
        [f'<section class="panel">Test metrics differ between the fits of: {escape(", ".join(different))}.</section>']
        if different
        else []
    )
    html = BASE_TEMPLATE.render(title=TITLE, rows=[STYLE, ABOUT_HTML, *warning, render_hardware_tabs(pages)])
    output = output_dir / "hgb_split_indices.html"
    output.write_text(html)
    print(f"Dashboard written to {output}")
