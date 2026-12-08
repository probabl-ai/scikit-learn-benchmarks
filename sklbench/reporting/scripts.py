"""Pages showing the generated script of a record (see `sklbench/codegen`).

The script is rendered again from the record's case with the current
templates, and compared by hash to the one that ran.
"""

from functools import lru_cache
from html import escape
import inspect
import json
from pathlib import Path
from urllib.parse import urlencode

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

from ..codegen import format_scripts, render_unformatted, script_hash
from ..codegen.facts import public_module
from ..config import Case, validate_case
from ..runners.estimator.loading import wrapped_estimators
from .envs import read_env
from .matching import BenchmarkRecord

SCRIPTS_DIR = "scripts"

BANNERS = {
    "ran": "This is the script that ran.",
    "changed": (
        "This is not the exact script that ran: it was generated again from "
        "the benchmark case, and the script templates changed since the run."
    ),
    "unrecorded": (
        "This may not be the exact script that ran: it was generated from the "
        "benchmark case, for a run from before the scripts were recorded."
    ),
}

# Page file name -> (title, unformatted script, hash recorded at run time),
# filled by `script_url` for `write_script_pages`.
_pages: dict[str, tuple[str, str, str | None]] = {}


@lru_cache(maxsize=None)
def _sklearn_estimators() -> dict:
    from sklearn.utils import all_estimators

    return dict(all_estimators())


@lru_cache(maxsize=None)
def _guessed_estimator_facts(library: str, estimator: str) -> dict | None:
    estimator_class = _sklearn_estimators().get(estimator)
    if estimator_class is None:
        return None
    # Records without facts are from when every fit went through its wrapper,
    # before `algorithm.phase_timings`.
    wrapped = wrapped_estimators.get((library, estimator))
    if wrapped is not None:
        module = f"sklbench.runners.estimator.wrappers.{wrapped.rsplit('.', 1)[0]}"
    else:
        # The other libraries follow the module layout of scikit-learn.
        sklearn_module = public_module("sklearn", estimator, estimator_class)
        module = library + sklearn_module.removeprefix("sklearn")
    return {
        "estimator_module": module,
        "accepts_random_state": "random_state" in inspect.signature(estimator_class).parameters,
    }


@lru_cache(maxsize=None)
def _dataset_facts() -> dict:
    """Facts of the datasets as they were when the records had none."""
    path = Path(__file__).parent / "dataset_facts.json"
    return json.loads(path.read_text(encoding="utf-8"))


def guess_facts(
    case: Case, runs: list[dict], sklearn_version: str | None = None
) -> dict | None:
    """Facts for a record that has none, without the benchmarked library.
    None when they can't be guessed."""
    facts = _guessed_estimator_facts(case.implementation.library, case.algorithm.estimator)
    if facts is None:
        return None
    facts = dict(facts)
    if runs and "random_state" in runs[0]:
        seed = (runs[0]["random_state"] or {}).get("estimator")
        facts["accepts_random_state"] = seed is not None
    data = case.data
    if data.generation_kwargs is None:
        if data.dataset not in _dataset_facts():
            return None
        facts["dataset"] = _dataset_facts()[data.dataset]
    if data.preprocessing_kind == "linear":
        if sklearn_version is None:
            return None
        facts["sklearn_version"] = [int(part) for part in sklearn_version.split(".")[:2]]
    if case.implementation.data_library == "torch":
        # The only benchmarked device without float64.
        facts["torch_max_float"] = "float32" if case.implementation.device == "mps" else "float64"
    return facts


def _software_env(record: BenchmarkRecord) -> dict:
    try:
        return read_env("software", record.software_hash)
    except FileNotFoundError:
        return {}


@lru_cache(maxsize=None)
def _validated(case_json: str) -> Case | None:
    try:
        return validate_case(json.loads(case_json))
    except ValueError:
        return None


def unformatted_script(record: BenchmarkRecord) -> tuple[str, str] | None:
    """`(title, script)`, None for a record that has no script: a case
    written before a change of the case format."""
    if record.raw_case is None:
        return None
    # Keys in their recorded order, which is the order of the arguments in the script.
    case = _validated(json.dumps(record.raw_case))
    if case is None:
        return None
    if record.script is None:
        sklearn = _software_env(record).get("runtime_imports", {}).get("sklearn", {})
        facts = guess_facts(case, record.runs, sklearn.get("version"))
        if facts is None:
            return None
    else:
        facts = record.script["facts"]
    try:
        return case.name(), render_unformatted(case, facts)
    except (KeyError, TypeError, ValueError):
        return None


def script_status(script: str, recorded_hash: str | None) -> str:
    """Key of `BANNERS` for a formatted script rendered again from a record."""
    if recorded_hash is None:
        return "unrecorded"
    return "ran" if script_hash(script) == recorded_hash else "changed"


def _run_parameters(record: BenchmarkRecord) -> dict:
    """What the commands of a script page depend on, besides the script."""
    parameters = {}
    env = _software_env(record).get("pixi_environment_name")
    if env:
        parameters["env"] = env
    repository = (record.script or {}).get("repository")
    if repository:
        parameters["commit"] = repository["commit"]
        if repository["dirty"]:
            parameters["dirty"] = 1
    return parameters


def script_url(record: BenchmarkRecord | None) -> str | None:
    """Link to the script page of `record`, relative to the root of the site.
    The page itself is written by `write_script_pages`."""
    if record is None:
        return None
    rendered = unformatted_script(record)
    if rendered is None:
        return None
    title, script = rendered
    recorded_hash = record.script["sha256"] if record.script else None
    # Records share a page when it would say the same thing.
    name = f"{script_hash(f'{recorded_hash} {script}')[:16]}.html"
    _pages[name] = (title, script, recorded_hash)
    # In the fragment, read by `_PAGE_JS`: one page per environment and
    # commit would multiply the pages of the site.
    parameters = urlencode(_run_parameters(record))
    return f"{SCRIPTS_DIR}/{name}" + (f"#{parameters}" if parameters else "")


_FORMATTER = HtmlFormatter(style="default")

# Not `BASE_TEMPLATE`: its inlined styles and scripts would weigh ten times
# the script itself, on thousands of pages.
_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <link rel="icon" type="image/svg+xml" href="{favicon_href}">
  <link href="style.css" rel="stylesheet">
  <script src="page.js" defer></script>
</head>
<body>
  <header class="site-header">
    <nav class="site-nav">
      <a class="site-home" href="../index.html">&larr; All dashboards</a>
    </nav>
    <h1>{title}</h1>
  </header>
  <main>
  <div class="page-row"><section class="panel">
    <p>{banner}</p>
    <p>To run it in the environment of the result, save it as
    <code>script.py</code> and run it from a checkout of the benchmark
    repository. It prints the times of each repeat.</p>
    <pre class="run-commands">git clone --filter=blob:none https://github.com/probabl-ai/scikit-learn-benchmarks
cd scikit-learn-benchmarks
<span id="checkout" hidden>git checkout <span id="commit"></span>
</span>pixi run -e <span id="env">ENV</span> python /path/to/script.py</pre>
    <p id="env-note"><code>ENV</code> is the pixi environment of the result.</p>
    <p id="commit-note" hidden>The commit of the run was not recorded: the
    latest versions of the repository and of its environments may differ
    from the ones of the run.</p>
    <p id="dirty-note" hidden>The run had uncommitted changes on top of this
    commit.</p>
    {code}
  </section></div>
  </main>
</body>
</html>
"""

# Fills the commands with the environment and commit of the result the
# page was opened from.
_PAGE_JS = """
const parameters = new URLSearchParams(location.hash.slice(1));
const show = (id, shown) => { document.getElementById(id).hidden = !shown; };
if (parameters.has("env")) {
  document.getElementById("env").textContent = parameters.get("env");
  show("env-note", false);
  show("commit-note", !parameters.has("commit"));
}
if (parameters.has("commit")) {
  document.getElementById("commit").textContent = parameters.get("commit");
  show("checkout", true);
  show("dirty-note", parameters.has("dirty"));
}
"""

_CODE_CSS = """
.run-commands { overflow-x: auto; font-size: 13px; line-height: 1.5; }
.highlight { background: none; }
.highlight pre { overflow-x: auto; font-size: 13px; line-height: 1.5; }
"""


def _page_html(title: str, script: str, status: str) -> str:
    from .html.templates import FAVICON_HREF

    return _PAGE.format(
        title=escape(title),
        favicon_href=FAVICON_HREF,
        banner=BANNERS[status],
        code=highlight(script, PythonLexer(), _FORMATTER),
    )


def write_script_pages(output_dir: Path) -> None:
    """Writes the pages of all the links handed out by `script_url`."""
    from .html.templates import BASE_CSS

    scripts_dir = output_dir / SCRIPTS_DIR
    scripts_dir.mkdir(parents=True, exist_ok=True)
    style = BASE_CSS + _FORMATTER.get_style_defs(".highlight") + _CODE_CSS
    (scripts_dir / "style.css").write_text(style, encoding="utf-8")
    (scripts_dir / "page.js").write_text(_PAGE_JS, encoding="utf-8")
    scripts = format_scripts([script for _, script, _ in _pages.values()])
    for (name, (title, _, recorded_hash)), script in zip(_pages.items(), scripts):
        page = _page_html(title, script, script_status(script, recorded_hash))
        (scripts_dir / name).write_text(page, encoding="utf-8")
