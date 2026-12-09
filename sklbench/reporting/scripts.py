"""The page showing the generated script of a record (see `sklbench/codegen`).

The orchestrator saves each script that runs as `results/scripts/<sha256>.py`
and keeps the hash in the record. The site has one page, `script.html`, which
downloads the script named in its URL fragment. Records from before the
scripts were saved have no link.
"""

from html import escape
from pathlib import Path
import shlex
from urllib.parse import urlencode

from .envs import read_env
from .matching import BenchmarkRecord

SCRIPT_PAGE = "script.html"
HIGHLIGHT_CDN = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1"


def script_url(record: BenchmarkRecord | None) -> str | None:
    """Link to the script of `record`, relative to the root of the site."""
    if record is None or record.script is None:
        return None
    # Read by `_PAGE_JS`.
    parameters = {"sha": record.script["sha256"]}
    try:
        env = read_env("software", record.software_hash).get("pixi_environment_name")
    except FileNotFoundError:
        env = None
    if env:
        parameters["env"] = env
    # `bench.env` and `bench.cpu_affinity` are set by the orchestrator, not
    # by the script.
    variables = record.case.get("env")
    if variables:
        parameters["vars"] = " ".join(
            f"{name}={shlex.quote(value)}" for name, value in variables.items()
        )
    if record.cpu_affinity:
        parameters["cpus"] = ",".join(map(str, record.cpu_affinity))
    repository = record.repository
    if repository:
        parameters["commit"] = repository["commit"]
        if repository["dirty"]:
            parameters["dirty"] = 1
    return f"{SCRIPT_PAGE}#{urlencode(parameters)}"


_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Benchmark script</title>
  <link rel="icon" type="image/svg+xml" href="{favicon_href}">
  <link href="{highlight_cdn}/styles/github.min.css" rel="stylesheet">
  <style>{css}</style>
  <script src="{highlight_cdn}/highlight.min.js"></script>
</head>
<body data-scripts-url="{scripts_url}">
  <header class="site-header">
    <h1>Benchmark script</h1>
  </header>
  <main>
  <div class="page-row"><section class="panel">
    <p>This is the script that ran. To run it in the environment of the
    result, download it and run it from a checkout of the benchmark
    repository. It prints the times of each repeat.</p>
    <pre class="run-commands">git clone --filter=blob:none https://github.com/probabl-ai/scikit-learn-benchmarks
cd scikit-learn-benchmarks
<span id="checkout" hidden>git checkout <span id="commit"></span>
</span>curl -L -o script.py <span id="script-url"></span>
<span id="vars"></span><span id="taskset"></span>pixi run -e <span id="env">ENV</span> python script.py</pre>
    <p id="env-note"><code>ENV</code> is the pixi environment of the result.</p>
    <p id="commit-note" hidden>The commit of the run was not recorded: the
    latest versions of the repository and of its environments may differ
    from the ones of the run.</p>
    <p id="cpus-note" hidden>The run was pinned to these CPUs
    (<code>taskset</code> is for Linux).</p>
    <p id="dirty-note" hidden>The run had uncommitted changes on top of this
    commit.</p>
    <p>To run it in an environment of yours instead, install what the script
    imports from the repository, then the libraries it benchmarks.</p>
    <pre class="run-commands">pip install "sklbench-script-lib[datasets] @ git+https://github.com/probabl-ai/scikit-learn-benchmarks<span id="pip-commit"></span>#subdirectory=script_lib"
curl -L -o script.py <span id="pip-script-url"></span>
python script.py</pre>
    <pre><code id="script" class="language-python">Loading the script...</code></pre>
  </section></div>
  </main>
  <script>{js}</script>
</body>
</html>
"""

_PAGE_JS = """
const parameters = new URLSearchParams(location.hash.slice(1));
const element = (id) => document.getElementById(id);
if (parameters.has("env")) {
  element("env").textContent = parameters.get("env");
  element("env-note").hidden = true;
  element("commit-note").hidden = parameters.has("commit");
}
if (parameters.has("vars")) {
  element("vars").textContent = parameters.get("vars") + " ";
}
if (parameters.has("cpus")) {
  element("taskset").textContent = `taskset -c ${parameters.get("cpus")} `;
  element("cpus-note").hidden = false;
}
if (parameters.has("commit")) {
  element("commit").textContent = parameters.get("commit");
  element("pip-commit").textContent = "@" + parameters.get("commit");
  element("checkout").hidden = false;
  element("dirty-note").hidden = !parameters.has("dirty");
}

const sha = parameters.get("sha") || "";
const url = new URL(`${document.body.dataset.scriptsUrl}/${sha}.py`, location.href).href;
element("script-url").textContent = url;
element("pip-script-url").textContent = url;
const code = element("script");
// The hash comes from the link: nothing else may end up in the URL.
if (!/^[0-9a-f]{64}$/.test(sha)) {
  code.textContent = "This link does not name a script.";
} else {
  fetch(url)
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.text();
    })
    .then((script) => {
      code.textContent = script;
      // Shown without colors when the highlighter could not be loaded.
      if (window.hljs) hljs.highlightElement(code);
    })
    .catch((error) => {
      code.textContent = `The script could not be loaded from ${url} (${error.message}).`;
    });
}
"""

_CODE_CSS = """
.run-commands, #script { overflow-x: auto; font-size: 13px; line-height: 1.5; }
pre code.hljs { background: none; padding: 0; }
"""


def write_script_page(output_dir: Path, scripts_url: str) -> None:
    """Writes the page of the links of `script_url`. `scripts_url` is where
    `results/scripts` is published: absolute, or relative to the page."""
    from .html.templates import BASE_CSS, FAVICON_HREF

    page = _PAGE.format(
        favicon_href=FAVICON_HREF,
        highlight_cdn=HIGHLIGHT_CDN,
        css=BASE_CSS + _CODE_CSS,
        scripts_url=escape(scripts_url.rstrip("/")),
        js=_PAGE_JS,
    )
    (output_dir / SCRIPT_PAGE).write_text(page, encoding="utf-8")
