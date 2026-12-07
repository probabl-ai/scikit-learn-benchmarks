"""Sole entry point for the full dashboard site: generates every dashboard
listed in DASHBOARDS (in-process, by calling each module's `generate()`)
plus the index page linking to them. CI (dashboard-pages.yml,
dashboard-preview-build.yml) and watch_dashboards.py just run this one
script - see index_comparison.py for the separate PR-comparison entry
point, which reads an unrelated ephemeral results/ dir and is never part
of this loop.
"""

from html import escape

from dashboards import (
    HARDWARE_NAMES,
    dashboard_output_dir,
    gen_hptuning_scalability,
)
from sklbench.reporting.envs import read_env, summarize_hardware_env
from sklbench.reporting.html import BASE_TEMPLATE, HARDWARE_TEMPLATE, render_software_tabs


ABOUT_HTML = """<section class="panel">
  <p>
  This branch of the site only holds one experiment: hyper-parameter searches
  with <dfn>threads</dfn> as outer workers on free-threaded Python, next to
  scikit-learn 1.10.0rc1 with <dfn>loky</dfn> <dfn>worker processes</dfn>. The
  dashboard explains the two variants and how to read it in its own intro.
  </p>
</section>"""


DASHBOARDS = [(gen_hptuning_scalability.TITLE, gen_hptuning_scalability, "hptuning_scalability.html")]

DASHBOARD_DESCRIPTIONS = {
    "hptuning_scalability.html": "Search time per fit against the outer <code>n_jobs</code>, with thread workers on free-threaded Python and with loky worker processes.",
}

# The machines of the experiment.
INDEX_HARDWARE = ["3b5e61", "332097", "224382", "96b480"]


def _hardware_overview_html() -> str:
    badges = [
        f"<h3>{escape(name)}</h3>"
        + HARDWARE_TEMPLATE.render(summarize_hardware_env(read_env("hardware", hardware_hash)))
        for hardware_hash, name in HARDWARE_NAMES.items()
        if hardware_hash in INDEX_HARDWARE
    ]
    return f"""
    <section class="panel">
      <h2>Benchmark hardware</h2>
      {render_software_tabs(badges)}
    </section>
    """


if __name__ == "__main__":
    output_dir = dashboard_output_dir()

    for _, module, _ in DASHBOARDS:
        module.generate(output_dir)

    links = "".join(
        f'<tr><td><a href="{href}">{label}</a></td>'
        f'<td>{DASHBOARD_DESCRIPTIONS[href]}</td></tr>'
        for label, _, href in DASHBOARDS
    )
    html = BASE_TEMPLATE.render(
        title="scikit-learn benchmark dashboard",
        home_url=None,
        rows=[
            ABOUT_HTML,
            f"""
            <section class="panel">
              <h2>Dashboards</h2>
              <table class="dashboard-list">
                {links}
              </table>
            </section>
            """,
            _hardware_overview_html(),
        ],
    )

    output = output_dir / "index.html"
    output.write_text(html)
    print(f"Dashboard written to {output}")
