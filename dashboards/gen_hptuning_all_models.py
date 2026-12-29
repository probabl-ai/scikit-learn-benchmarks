"""Realistic hyper-parameter searches of `configs/hptuning_all_models.py`,
compared across machines, scikit-learn builds and with scikit-learn-intelex.

A "machine" here is a (hardware, logical CPUs used) pair: a run bound to one
socket of a server has the hardware hash of the whole server, and only the
thread count of its software environment tells it apart. Machines are placed
by their physical cores: two SMT siblings are far from two cores.

Every point is the mean of the runs of a search, with a bar from the fastest
run to the slowest one.
"""
from collections import defaultdict
from dataclasses import dataclass
from html import escape
import math
from pathlib import Path
from statistics import mean
from textwrap import wrap

from plotly import graph_objects as go

from dashboards import HARDWARE_COLORS, HARDWARE_NAMES
from dashboards.gen_hptuning_scalability import search_result
from sklbench.reporting.envs import read_env, software_build_name
from sklbench.reporting.html import (
    BASE_TEMPLATE,
    DATE_RANGE_TEMPLATE,
    PLOT_TEMPLATE,
    detailed_results_table_html,
    format_duration_ms,
    render_software_tabs,
)
from sklbench.reporting.html.plot import REFERENCE_LINE_COLOR
from sklbench.reporting.matching import (
    BenchmarkRecord, date_range, matches_source_configs, read_benchmark_records,
)


TITLE = "Realistic hyper-parameter searches"
SOURCE_CONFIGS = ["configs/hptuning_all_models.py"]
SOURCE_ENVS = ["sklearn-pypi", "sklearn-cf-mkl", "sklearn-cf-default", "intel"]
# The `intel` pixi env runs the estimators of sklearnex; plots name the library.
ENV_LABELS = {"intel": "sklearnex"}

BASELINE_ENV = "sklearn-pypi"
# Tabs of "All the searches". No machine has both conda-forge builds.
BUILD_TABS = {
    "PyPI": ["sklearn-pypi"],
    "conda-forge": ["sklearn-cf-mkl", "sklearn-cf-default"],
    "sklearnex": ["sklearnex"],
}
ENV_SYMBOLS = {"sklearn-pypi": "circle", "sklearn-cf-mkl": "diamond", "sklearn-cf-default": "square", "sklearnex": "triangle-up"}
ENV_LEGEND_GLYPHS = {"circle": "●", "diamond": "◆", "square": "■", "triangle-up": "▲"}

ESTIMATOR_ORDER = [
    "LogisticRegression",
    "Ridge",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
    "KMeans",
]

ABOUT_HTML = """<section class="panel">
  <p>This dashboard times 16 realistic <dfn>hyperparameters</dfn> searches, one
  per (model, dataset) pair, each on all the <dfn>logical CPUs</dfn> of the machine.
  It answers three questions: how much faster a search gets on a bigger machine,
  whether the <dfn>conda-forge</dfn> <dfn>build</dfn> of scikit-learn
  changes anything compared to the <dfn>PyPI</dfn> one, and what
  sklearnex brings on x86 CPUs.</p>
  <p>A search fits the same <dfn>candidates</dfn> on the same <dfn>CV splits</dfn>
  on every machine. It runs several fits at a time, each with 1 to 16
  <dfn>threads</dfn>: enough for a fit to have at most 1 GiB of memory per thread.
  So a search keeps every logical CPU busy, and needs about 1 GiB for each.</p>
  <details class="about-section">
    <summary>How to read</summary>
    <p>Each search ran twice. A point or a bar is the mean of the two runs, and
    the thin line goes from the fastest run to the slowest one.</p>
    <ul>
      <li>"All the searches" is the time to run the 16 searches one after the
      other, with one tab per build. sklearnex only runs 12 of them, so its
      totals don't compare with the ones of the other tabs.</li>
      <li>"Each search" has one plot per search, with one point per machine and
      build. The x-axis is the number of <dfn>physical cores</dfn> of the machine
      (the searches use all their logical CPUs, two per core with <dfn>SMT</dfn>),
      and both axes are in log scale. The dashed line is the <dfn>perfect-scaling line</dfn>
      from the smallest machine: points above it got less out of their cores.</li>
      <li>Its "CPU time" tab sums the time of the fits and of their scoring,
      times their number of threads. It is the same work on every machine: when
      it is higher, the logical CPUs are slower while they are all busy (two
      SMT threads share one core, memory bandwidth, lower frequency). When the <dfn>wall-clock time</dfn> is
      high but the CPU time isn't, CPUs sat idle during the search.</li>
      <li>"conda-forge vs PyPI" gives the <dfn>speed-up</dfn> of the conda-forge
      build over the PyPI one on the same machine. Above 1x (green), conda-forge
      is faster. The conda-forge build uses <dfn>MKL</dfn> on x86 machines and
      <dfn>OpenBLAS</dfn> on the ARM one.</li>
    </ul>
    <p>A machine named with "N of M logical CPUs" ran the searches on a part of
    its CPUs only (one socket of the two).</p>
    <p>sklearnex runs 12 of the 16 searches: it has no HistGradientBoosting. It
    runs on scikit-learn 1.9.1 and the builds on 1.10, so some of the
    differences can come from scikit-learn itself. Its forests don't support
    missing values, so their pipelines impute them first. Hover the points
    to compare the best scores.</p>
  </details>
  <p>On the benchmarked cases:</p>
  <ul>
    <li>Bigger machines finish the searches faster, but less than
    proportionally to their number of cores. One socket of the <b>Xeon</b>
    server (86 cores) is no faster than the 64-core VMs, and its second socket
    brings well under 2x.</li>
    <li>The build doesn't matter for <b>random forests</b>, <b>extra-trees</b>
    and <b>HistGradientBoosting</b>.</li>
    <li>For the <b>linear models</b> and <b>KMeans</b>, <b>MKL</b> can help or
    hurt depending on the machine: it speeds up some searches on the Xeon
    server and slows the same ones down on the AMD EPYC VM.</li>
    <li><b>sklearnex</b> speeds up the <b>random forests</b> searches on every
    x86 machine, but it is 3 to 4 times slower for <b>LogisticRegression</b> on
    bank_marketing and amazon_employee_access. It changes little for
    <b>KMeans</b>. With <b>extra-trees</b>, it reaches a lower score on
    year_prediction_msd.</li>
  </ul>
</section>"""


@dataclass(frozen=True)
class Machine:
    hardware_hash: str
    n_cpus: int
    n_cpus_total: int
    n_cores_total: int

    @property
    def partial(self) -> bool:
        return self.n_cpus < self.n_cpus_total

    @property
    def n_cores(self) -> int:
        return round(self.n_cores_total * self.n_cpus / self.n_cpus_total)

    @property
    def label(self) -> str:
        name = HARDWARE_NAMES.get(self.hardware_hash, self.hardware_hash)
        if self.partial:
            name += f" ({self.n_cpus} of {self.n_cpus_total} logical CPUs)"
        return name

    @property
    def color(self) -> str:
        return HARDWARE_COLORS.get(self.hardware_hash, "#666666")


@dataclass
class Search:
    record: BenchmarkRecord
    machine: Machine
    env: str
    key: tuple[str, str]

    @property
    def wall_s(self) -> list[float]:
        return [run["duration_s"] for run in self.record.runs if "duration_s" in run]

    @property
    def cpu_s(self) -> list[float]:
        threads = self.record.case["hptuning"]["threads_per_fit"]
        return [
            threads * sum(task["fit_time_s"] + task["score_time_s"] for task in run["cv_task_times"])
            for run in self.record.runs
            if "cv_task_times" in run
        ]

    @property
    def best_score(self) -> str:
        """Best cross-validated score of the search, with its metric."""
        runs = [run for run in self.record.runs if "best_score" in run]
        if not runs:
            return "no score"
        return f"best {runs[0]['scoring']} {mean(run['best_score'] for run in runs):.4f}"

    @property
    def title(self) -> str:
        return " / ".join(self.key)

    @property
    def subtitle(self) -> str:
        hptuning = self.record.case["hptuning"]
        # Records from before the scripts drew their candidates list them.
        n_candidates = hptuning.get("n_candidates") or len(hptuning["candidates"])
        return (
            f"{n_candidates} candidates x {hptuning.get('n_splits', 3)} splits, "
            f"{hptuning['threads_per_fit']} thread(s) per fit"
        )


def _env(record: BenchmarkRecord) -> str:
    name = software_build_name(record.software_hash)
    return ENV_LABELS.get(name, name)


def _n_cpus(software_hash: str) -> int:
    return max(info["num_threads"] for info in read_env("software", software_hash)["threadpool_info"])


def _machine(record: BenchmarkRecord) -> Machine:
    cpu = read_env("hardware", record.hardware_hash)["CPU"]
    return Machine(
        record.hardware_hash,
        _n_cpus(record.software_hash),
        cpu["logical_cpus"],
        cpu["physical_cores"],
    )


def _key_order(key: tuple[str, str]) -> tuple:
    estimator, dataset = key
    order = ESTIMATOR_ORDER.index(estimator) if estimator in ESTIMATOR_ORDER else len(ESTIMATOR_ORDER)
    return (order, dataset)


def read_searches() -> list[Search]:
    """The latest record of each (machine, build, search) that has timings."""
    records = [
        record
        for record in read_benchmark_records()
        if matches_source_configs(record.case, SOURCE_CONFIGS) and record.runs
    ]
    latest: dict[tuple, Search] = {}
    for record in records:
        search = Search(
            record=record,
            machine=_machine(record),
            env=_env(record),
            key=(record.case["algorithm"]["estimator"], record.case["data"]["dataset"]),
        )
        if not search.wall_s:
            continue
        slot = (search.machine, search.env, search.key)
        current = latest.get(slot)
        if current is None or record.timestamp_recorded > current.record.timestamp_recorded:
            latest[slot] = search
    return list(latest.values())


def _machines(searches: list[Search]) -> list[Machine]:
    return sorted({search.machine for search in searches}, key=lambda m: (m.n_cores, m.label))


def _duration(seconds: float) -> str:
    return format_duration_ms(seconds * 1000)


def _spread(values: list[float]) -> str:
    if len(values) < 2:
        return "1 run"
    return f"{len(values)} runs: {_duration(min(values))} to {_duration(max(values))}"


def _figure_html(fig: go.Figure, height: int) -> str:
    fig.update_layout(template=PLOT_TEMPLATE)
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True},
        default_width="100%",
        default_height=f"{height}px",
    )


def _totals_html(searches: list[Search]) -> str:
    """Time of all the searches on each machine, with one tab per build."""
    n_searches = len({search.key for search in searches})
    tabs = {}
    for label, envs in BUILD_TABS.items():
        runs = [search for search in searches if search.env in envs]
        rows, incomplete = _totals(runs)
        if rows:
            tabs[label] = (rows, incomplete, len({search.key for search in runs}))
    if not tabs:
        return ""
    # The same x-axis on all the tabs, to compare the builds when switching.
    x_max = 1.03 * max(high for rows, _, _ in tabs.values() for *_, high in rows) / 60
    return (
        '<section class="panel"><h2>All the searches</h2>'
        + render_software_tabs(
            [
                _totals_plot_html(label, rows, incomplete, n_keys, n_searches, x_max)
                for label, (rows, incomplete, n_keys) in tabs.items()
            ],
            labels=list(tabs),
        )
        + "</section>"
    )


def _totals(searches: list[Search]) -> tuple[list[tuple], list[str]]:
    """(machine, mean, fastest, slowest) total times in seconds of the machines
    that ran all of `searches`, and the labels of the other ones."""
    n_keys = len({search.key for search in searches})
    rows, incomplete = [], []
    for machine in _machines(searches):
        runs = [s for s in searches if s.machine == machine]
        if len(runs) < n_keys:
            incomplete.append(f"{machine.label} ({len(runs)} of {n_keys} searches)")
            continue
        rows.append((
            machine,
            sum(mean(s.wall_s) for s in runs),
            sum(min(s.wall_s) for s in runs),
            sum(max(s.wall_s) for s in runs),
        ))
    return rows, incomplete


def _totals_plot_html(
    build: str, rows: list[tuple], incomplete: list[str], n_keys: int, n_searches: int, x_max: float
) -> str:
    slowest = max(total for _, total, _, _ in rows)
    fig = go.Figure(go.Bar(
        y=[machine.label for machine, *_ in rows],
        x=[total / 60 for _, total, _, _ in rows],
        orientation="h",
        marker={
            "color": [machine.color for machine, *_ in rows],
            "opacity": [0.55 if machine.partial else 1 for machine, *_ in rows],
        },
        error_x={
            "type": "data",
            "symmetric": False,
            "array": [(high - total) / 60 for _, total, _, high in rows],
            "arrayminus": [(total - low) / 60 for _, total, low, _ in rows],
            "color": "#222832",
            "thickness": 1.2,
            "width": 4,
        },
        text=[
            f"  {total / 60:.0f} min, {slowest / total:.1f}x, {machine.n_cores} cores"
            for machine, total, _, _ in rows
        ],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.1f} min<extra></extra>",
    ))
    fig.update_layout(
        xaxis={"title": f"minutes for the {n_keys} searches ({build})", "range": [0, x_max]},
        yaxis={"autorange": "reversed"},
        margin={"l": 340, "r": 190, "t": 10, "b": 44},
        bargap=0.3,
    )
    note = ""
    if n_keys < n_searches:
        note += (
            f'<p class="plot-subtitle">{escape(build)} runs {n_keys} of the {n_searches} searches: '
            "don't compare these totals with the ones of the other tabs.</p>"
        )
    if incomplete:
        note += (
            '<p class="plot-subtitle">Not shown, still incomplete: '
            f"{escape(', '.join(incomplete))}.</p>"
        )
    return f"{note}{_figure_html(fig, 70 + 44 * len(rows))}"


def _log_ticks(low: float, high: float) -> list[float]:
    """1, 2 and 5 times the powers of ten around [low, high]."""
    ticks = [
        factor * 10**exponent
        for exponent in range(math.floor(math.log10(low)) - 1, math.ceil(math.log10(high)) + 1)
        for factor in (1, 2, 5)
    ]
    below = max((tick for tick in ticks if tick <= low), default=low)
    above = min((tick for tick in ticks if tick >= high), default=high)
    return [tick for tick in ticks if below <= tick <= above]


def _legend_html(searches: list[Search]) -> str:
    """One legend for the grid: every plot has the same machines and builds."""
    items = []
    for machine in _machines(searches):
        fill = "transparent" if machine.partial else machine.color
        items.append(
            f'<span style="white-space: nowrap"><span style="display: inline-block; width: 10px; '
            f"height: 10px; border-radius: 50%; border: 2px solid {machine.color}; "
            f'background: {fill}; margin-right: 5px"></span>{escape(machine.label)}</span>'
        )
    for env in sorted({search.env for search in searches}):
        glyph = ENV_LEGEND_GLYPHS.get(ENV_SYMBOLS.get(env), "✕")
        items.append(f'<span style="white-space: nowrap">{glyph} {escape(env)}</span>')
    items.append('<span style="white-space: nowrap">- - perfect scaling</span>')
    return (
        '<div class="plot-subtitle" style="display: flex; flex-wrap: wrap; gap: 4px 18px; '
        f'margin: 8px 0 12px">{"".join(items)}</div>'
    )


def _search_plot_html(runs: list[Search], metric: str) -> str:
    values = {id(s): getattr(s, metric) for s in runs}
    runs = [s for s in runs if values[id(s)]]
    fig = go.Figure()
    for search in sorted(runs, key=lambda s: (s.machine.n_cores, s.machine.label, s.env)):
        ys = values[id(search)]
        center = mean(ys)
        fig.add_trace(go.Scatter(
            name=f"{search.machine.label}, {search.env}",
            x=[search.machine.n_cores],
            y=[center],
            mode="markers",
            marker={
                "color": search.machine.color,
                "symbol": ENV_SYMBOLS.get(search.env, "x") + ("-open" if search.machine.partial else ""),
                "size": 10,
                "line": {"width": 1.5, "color": search.machine.color},
            },
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [max(ys) - center],
                "arrayminus": [center - min(ys)],
                "thickness": 1.2,
                "width": 3,
            },
            hovertemplate=(
                f"{search.machine.label}<br>{search.env}, {search.machine.n_cores} cores, "
                f"{search.machine.n_cpus} logical CPUs<br>"
                f"{_duration(center)} ({_spread(ys)})<br>{search.best_score}<extra></extra>"
            ),
            showlegend=False,
        ))
    baseline = [s for s in runs if s.env == BASELINE_ENV] or runs
    if baseline and metric == "wall_s":
        smallest = min(baseline, key=lambda s: s.machine.n_cores)
        x0, y0 = smallest.machine.n_cores, mean(values[id(smallest)])
        x1 = max(s.machine.n_cores for s in runs)
        fig.add_trace(go.Scatter(
            name="perfect scaling",
            x=[x0, x1],
            y=[y0, y0 * x0 / x1],
            mode="lines",
            line={"color": REFERENCE_LINE_COLOR, "dash": "dash", "width": 1},
            hoverinfo="skip",
            showlegend=False,
        ))
    ticks = sorted({s.machine.n_cores for s in runs})
    all_values = [value for s in runs for value in values[id(s)]]
    y_ticks = _log_ticks(min(all_values), max(all_values))
    fig.update_layout(
        xaxis={
            "title": "physical cores",
            "type": "log",
            "tickmode": "array",
            "tickvals": ticks,
            "ticktext": [str(tick) for tick in ticks],
        },
        yaxis={
            "title": "search time (s)" if metric == "wall_s" else "CPU time (s)",
            "type": "log",
            "tickmode": "array",
            "tickvals": y_ticks,
            "ticktext": [f"{tick:,.0f}" for tick in y_ticks],
            "range": [math.log10(y_ticks[0]) - 0.03, math.log10(y_ticks[-1]) + 0.03],
        },
        margin={"l": 60, "r": 15, "t": 10, "b": 44},
    )
    return _figure_html(fig, 300)


def _grid_html(searches: list[Search], metric: str) -> str:
    by_key: dict[tuple, list[Search]] = defaultdict(list)
    for search in searches:
        by_key[search.key].append(search)
    cells = []
    for key in sorted(by_key, key=_key_order):
        runs = by_key[key]
        plot = _search_plot_html(runs, metric)
        cells.append(
            f'<section class="plot-cell"><h3>{escape(runs[0].title)}</h3>'
            f'<div class="plot-subtitle">{escape(runs[0].subtitle)}</div>{plot}</section>'
        )
    return (
        _legend_html(searches)
        + '<section class="plot-grid" '
        'style="grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));">'
        + "".join(cells)
        + "</section>"
        # A plot is drawn when its cell is parsed, before the next cells
        # narrow the row.
        + '<script>window.addEventListener("load", () => window.dispatchEvent(new Event("resize")));'
        "</script>"
    )


def _builds_html(searches: list[Search]) -> str:
    """Speed-up of the conda-forge build over the PyPI one, per search and machine."""
    searches = [search for search in searches if search.env not in ENV_LABELS.values()]
    by_slot = {(s.machine, s.key): {} for s in searches}
    for search in searches:
        by_slot[(search.machine, search.key)][search.env] = search
    machines = [
        machine
        for machine in _machines(searches)
        if any(machine == m and len(envs) > 1 and BASELINE_ENV in envs for (m, _), envs in by_slot.items())
    ]
    if not machines:
        return ""
    keys = sorted({search.key for search in searches}, key=_key_order)
    columns, z, text, hover = [], [], [], []
    for machine in machines:
        other_envs = {
            env for (m, _), envs in by_slot.items() if m == machine for env in envs if env != BASELINE_ENV
        }
        for env in sorted(other_envs):
            columns.append("<br>".join([*wrap(machine.label, 14), *wrap(env, 14)]))
    for key in keys:
        z_row, text_row, hover_row = [], [], []
        for machine in machines:
            envs = by_slot.get((machine, key), {})
            other_envs = sorted({
                env for (m, _), es in by_slot.items() if m == machine for env in es if env != BASELINE_ENV
            })
            for env in other_envs:
                base, other = envs.get(BASELINE_ENV), envs.get(env)
                if base is None or other is None:
                    z_row.append(None)
                    text_row.append("")
                    hover_row.append("no result")
                    continue
                speedup = mean(base.wall_s) / mean(other.wall_s)
                z_row.append(math.log2(speedup))
                text_row.append(f"{speedup:.2f}x")
                hover_row.append(
                    f"{BASELINE_ENV}: {_duration(mean(base.wall_s))} ({_spread(base.wall_s)}), {base.best_score}<br>"
                    f"{env}: {_duration(mean(other.wall_s))} ({_spread(other.wall_s)}), {other.best_score}"
                )
        z.append(z_row)
        text.append(text_row)
        hover.append(hover_row)
    fig = go.Figure(go.Heatmap(
        z=z,
        x=columns,
        y=[" / ".join(key) for key in keys],
        text=text,
        texttemplate="%{text}",
        customdata=hover,
        hovertemplate="%{y}<br>%{customdata}<extra></extra>",
        colorscale=[[0, "#c2410c"], [0.5, "#f3f4f6"], [1, "#15803d"]],
        zmin=-1,
        zmax=1,
        xgap=3,
        ygap=3,
        showscale=False,
    ))
    fig.update_layout(
        xaxis={"side": "top", "tickangle": 0, "tickfont": {"size": 11}},
        yaxis={"autorange": "reversed"},
        margin={"l": 340, "r": 10, "t": 120, "b": 10},
    )
    return (
        '<section class="panel"><h2>conda-forge vs PyPI</h2>'
        '<p class="plot-subtitle">Speed-up of the conda-forge build over the PyPI one on the same '
        "machine (search time). Above 1x, conda-forge is faster.</p>"
        f"{_figure_html(fig, 150 + 30 * len(keys))}</section>"
    )


def _detailed_results_html(searches: list[Search]) -> str:
    labels = {id(s.record): f"{s.machine.label}, {s.env}" for s in searches}
    order = {id(s.record): (_key_order(s.key), s.machine.n_cores) for s in searches}
    results = [result for s in searches if (result := search_result(s.record))]
    return detailed_results_table_html(
        "hptuning_all_models",
        {},
        baseline_label="",
        variant_label=lambda result: labels[id(result.record)],
        comparison_key=lambda result: (
            f"{order[id(result.record)][0]} {order[id(result.record)][1]:06d}"
        ),
        unmatched_candidate_results=results,
        variant_column_title="Machine and build",
        hide_empty_columns=True,
    )


def generate(output_dir: Path) -> None:
    searches = read_searches()
    rows = [ABOUT_HTML]
    if searches:
        rows += [
            DATE_RANGE_TEMPLATE.render(**date_range([s.record for s in searches])),
            _totals_html(searches),
            '<section class="panel"><h2>Each search</h2>'
            + render_software_tabs(
                [_grid_html(searches, "wall_s"), _grid_html(searches, "cpu_s")],
                labels=["Search time", "CPU time"],
            )
            + "</section>",
            _builds_html(searches),
            _detailed_results_html(searches),
        ]
    html = BASE_TEMPLATE.render(title=TITLE, rows=[row for row in rows if row])
    output = output_dir / "hptuning_all_models.html"
    output.write_text(html)
    print(f"Dashboard written to {output}")
