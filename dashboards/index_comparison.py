"""Entry point for .github/workflows/pr-comparison.yml: a table-based
before/after comparison between a PR branch's sklearn-dev build and the
scikit-learn `main` sklearn-dev baseline, both benchmarked on the same
self-hosted runner in one CI job.

Separate entry point from dashboards/index.py (the full dashboard site,
generated from the repo's full committed results/) because this script's
`results/` is instead an ephemeral, CI-produced directory (see
.github/workflows/pr-comparison.yml) containing only the two runs being
compared, and it would fail loudly if pointed at the real one (see below).
By default `__main__` below only generates this comparison table; to also
publish one of this repo's other dashboards/gen_*.py dashboards against
that same ephemeral results/ for a given PR-comparison run, add a
`module.generate(output_dir)` call there for it (see the commented-out
example) and include that edit in the PR.

Unlike those other dashboards, there's exactly one hardware_hash, and
exactly one base + one variant sklearn-dev build per pixi env being
compared (usually just one env; a `runs:` directive entry - see
COMPARISONS_PR.md - can compare more than one, e.g. sklearn-dev and
sklearn-dev-libomp, in which case each env is matched/labeled
independently and merged into one table). This script assumes that shape
rather than defending against the general multi-hardware/multi-build case
the other dashboards handle: its only caller is that one CI job, so a shape
mismatch here means the pipeline itself is broken, not "no data yet".
"""

from html import escape
import os
import re

from dashboards import dashboard_output_dir
from sklbench.reporting.utils import groupby, stable_json, without_keys
from sklbench.reporting.matching import (
    append_iterations_warning, append_solver_warning,
    read_all_results,
    read_failed_records,
    find_matches,
    date_range,
    BenchmarkRecord,
    MatchWarning,
    MethodResult,
)
from sklbench.reporting.envs import (
    FLAMEGRAPH_VIEWER_BASE_URL,
    JSON_VIEWER_BASE_URL,
    hosted_viewer_url_fn,
    json_viewer_url,
    profile_viewer_url,
    read_env,
    software_build_name,
    summarize_hardware_env,
)
from sklbench.reporting.html import (
    BASE_TEMPLATE,
    DATE_RANGE_TEMPLATE,
    HARDWARE_TEMPLATE,
    detailed_results_table_html,
)


from sklbench.reporting.scripts import write_script_page


SKLEARN_DEV_PIXI_ENV = "sklearn-dev"
# Matches "sklearn-dev@..." as well as pixi-env variants of it, e.g.
# "sklearn-dev-libomp@..." (see configs/_utils/implementations.py).
_SKLEARN_DEV_BUILD_RE = re.compile(rf"^{re.escape(SKLEARN_DEV_PIXI_ENV)}-?.*@")


def _is_sklearn_dev_build(build_name: str) -> bool:
    return bool(_SKLEARN_DEV_BUILD_RE.match(build_name))


# The `owner:ref` baseline of the comparison, from the directive's
# `sklearn_base_ref` (see COMPARISONS_PR.md).
BASE_REF = os.environ.get("SKLBENCH_PR_COMPARE_BASE", "scikit-learn:main").split(":", 1)[1]


def _base_build(builds: list[str]) -> str | None:
    """The `sklearn-dev@<owner>:<BASE_REF>` build among `builds`."""
    return next((build for build in builds if build.rsplit(":", 1)[-1] == BASE_REF), None)


def _branch_label(build_name: str) -> str:
    """Strip the `sklearn-dev@owner:` prefix off a build name, leaving just
    the ref/branch (e.g. "sklearn-dev@cakedev0:ridge/optim_cholesky" ->
    "ridge/optim_cholesky") - the owner is noise in a table whose whole point
    is comparing two branches of the same PR. A full commit sha is cut to 8
    characters."""
    ref = build_name.rsplit(":", 1)[-1]
    return ref[:8] if re.fullmatch(r"[0-9a-f]{40}", ref) else ref


def _env_of(build_name: str) -> str:
    """The pixi env a build name was built under (e.g.
    "sklearn-dev-libomp@cakedev0:ridge/optim_cholesky" -> "sklearn-dev-libomp"),
    per `software_build_name`'s `{pixi_env}@{owner:ref}` format. A `runs:`
    directive entry (see COMPARISONS_PR.md) can run the same sklearn_ref vs
    main comparison under more than one such pixi env, in which case
    matching/labels are scoped per env group below rather than assuming
    exactly one base + one variant build overall."""
    return build_name.split("@", 1)[0]


def _case_key(case: dict) -> str:
    """Case identity ignoring implementation/max_bins - shared by a base
    result and the candidate(s) it would be compared against."""
    return stable_json(without_keys(case, excluded_names={"implementation", "max_bins"}))


def result_matches(
    base_res: MethodResult, candidate: MethodResult
) -> tuple[bool, list[MatchWarning]]:
    warnings = []
    append_iterations_warning(base_res, candidate, warnings)
    append_solver_warning(base_res, candidate, warnings)
    return base_res.minimal_match_key == candidate.minimal_match_key, warnings


def _sklearn_commit_url(software_hash: str) -> str | None:
    """A GitHub commit-view URL for the scikit-learn checkout `software_hash`
    was built from, or None if that info isn't there (e.g. a failed-only
    build whose env capture never ran). `sklearn-dev` builds always source
    scikit-learn from a git checkout (see scripts/setup_sklearn_ref.sh), so
    `git_info` should always resolve to remote+commit in practice."""
    git_info = read_env("software", software_hash).get("runtime_imports", {}).get("sklearn", {}).get("git")
    if not git_info:
        return None
    commit = git_info.get("commit")
    owner_repo_match = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?$", git_info.get("remote", ""))
    if not commit or not owner_repo_match:
        return None
    owner, repo = owner_repo_match.groups()
    return f"https://github.com/{owner}/{repo}/commit/{commit}"


def _first_source(results: list[MethodResult], failed: list[BenchmarkRecord]):
    """A software_hash to source a build's scikit-learn commit link from -
    handles the (unlikely but possible) case where every case for one side
    failed outright."""
    source = results[0] if results else (failed[0] if failed else None)
    return source.software_hash if source is not None else None


def _impl_label(case: dict) -> str:
    """Short human-readable implementation label for a benchmark case."""
    impl = case.get("implementation") or {}
    lib = impl.get("library", "sklearn")
    data_lib = impl.get("data_library")
    device = impl.get("device")
    if lib == "sklearn":
        if data_lib:
            return f"{data_lib} {device}" if device else data_lib
        return "numpy"
    if device:
        return f"{lib} {device}"
    return lib


def _is_numpy_cpu_result(result: MethodResult) -> bool:
    impl = result.case.get("implementation") or {}
    return (
        impl.get("library", "sklearn") == "sklearn"
        and impl.get("data_library") is None
        and impl.get("device") in (None, "cpu")
    )


def _variant_label(result: MethodResult) -> str:
    build = software_build_name(result.software_hash)
    label = _branch_label(build) if _is_sklearn_dev_build(build) else build
    return f"{label} ({_impl_label(result.case)})"


if __name__ == "__main__":
    results = read_all_results()
    failed_records = read_failed_records()

    if not results and not failed_records:
        raise SystemExit("No benchmark results found under results/ - nothing to compare.")

    hardware_hashes = {r.hardware_hash for r in results} | {
        r.hardware_hash for r in failed_records
    }
    if len(hardware_hashes) != 1:
        raise SystemExit(
            "Expected results from exactly one hardware_hash (this dashboard assumes a "
            f"single self-hosted runner), found {len(hardware_hashes)}: {sorted(hardware_hashes)}."
        )
    (hardware_hash,) = hardware_hashes

    by_build = groupby(results, lambda r: software_build_name(r.software_hash))
    failed_by_build = groupby(failed_records, lambda r: software_build_name(r.software_hash))
    all_builds = sorted(set(by_build) | set(failed_by_build))

    dev_builds = [b for b in all_builds if _is_sklearn_dev_build(b)]
    ref_builds = [b for b in all_builds if not _is_sklearn_dev_build(b)]
    if not dev_builds:
        raise SystemExit(f"Expected at least one sklearn-dev@... build in results/, found: {all_builds}.")

    # A `runs:` directive entry can compare the same sklearn_ref against main
    # under more than one pixi env (see _env_of) - exactly one base + one
    # variant build per env group, matched/labeled independently per group,
    # never across envs.
    builds_by_env = groupby(dev_builds, _env_of)
    env_groups: list[tuple[str, str, str]] = []  # (env, base_build, variant_build)
    for env, env_builds in sorted(builds_by_env.items()):
        env_base_build = _base_build(env_builds)
        if env_base_build is None:
            raise SystemExit(f"No {env}@...:{BASE_REF} baseline build found among: {env_builds}.")
        env_variant_builds = [b for b in env_builds if b != env_base_build]
        if len(env_variant_builds) != 1:
            raise SystemExit(
                f"Expected exactly one PR-branch build besides the {env_base_build!r} baseline "
                f"for env {env!r}, found {len(env_variant_builds)}: {env_variant_builds}."
            )
        env_groups.append((env, env_base_build, env_variant_builds[0]))

    base_branch_labels = {_branch_label(base) for _, base, _ in env_groups}
    if len(base_branch_labels) != 1:
        raise SystemExit(f"Expected the same baseline branch across all envs, found: {sorted(base_branch_labels)}.")
    variant_branch_labels = {_branch_label(variant) for _, _, variant in env_groups}
    if len(variant_branch_labels) != 1:
        raise SystemExit(
            f"Expected the same PR-branch across all envs (one shared sklearn_ref), "
            f"found: {sorted(variant_branch_labels)}."
        )
    (base_branch_label,) = base_branch_labels
    (variant_branch_label,) = variant_branch_labels

    multi_env = len(env_groups) > 1 or bool(ref_builds)

    matches = []
    unmatched_base_results = []
    unmatched_variant_results = []
    failed_records_for_table: list[tuple[BenchmarkRecord, str]] = []
    primary_base_results: list[MethodResult] = []
    for env, base_build, variant_build in env_groups:
        base_results = by_build.get(base_build, [])
        variant_results = by_build.get(variant_build, [])
        base_failed = failed_by_build.get(base_build, [])
        variant_failed = failed_by_build.get(variant_build, [])

        # Prefer NumPy CPU results as the baseline when present, so GPU
        # implementations (torch/cupy) and reference envs (cuml/intel/pypi)
        # all compare against the same CPU baseline.
        cpu_base_results = [r for r in base_results if _is_numpy_cpu_result(r)]
        effective_base = cpu_base_results or base_results
        if not primary_base_results:
            primary_base_results = effective_base

        matches.extend(find_matches(effective_base, variant_results, result_matches))

        base_by_case_key = groupby(effective_base, lambda r: _case_key(r.case))
        variant_by_case_key = groupby(variant_results, lambda r: _case_key(r.case))
        unmatched_variant_results.extend(
            r for record in base_failed for r in variant_by_case_key.get(_case_key(record.case), [])
            if _case_key(record.case) not in base_by_case_key
        )
        unmatched_base_results.extend(
            r for record in variant_failed for r in base_by_case_key.get(_case_key(record.case), [])
            if _case_key(record.case) not in variant_by_case_key
        )

        failed_records_for_table.extend(
            (record, f"{_branch_label(base_build)} ({_impl_label(record.case)})")
            for record in base_failed
        )
        failed_records_for_table.extend(
            (record, f"{_branch_label(variant_build)} ({_impl_label(record.case)})")
            for record in variant_failed
        )

    if not primary_base_results and "sklearn-pypi" in by_build:
        primary_base_results = by_build["sklearn-pypi"]
        for _, _, variant_build in env_groups:
            matches.extend(find_matches(primary_base_results, by_build.get(variant_build, []), result_matches))

    for ref_build in ref_builds:
        if primary_base_results and ref_build == "sklearn-pypi" and primary_base_results is by_build.get("sklearn-pypi"):
            continue
        ref_results = by_build.get(ref_build, [])
        ref_failed = failed_by_build.get(ref_build, [])
        matches.extend(find_matches(primary_base_results, ref_results, result_matches))
        failed_records_for_table.extend(
            (record, f"{ref_build} ({_impl_label(record.case)})")
            for record in ref_failed
        )

    matches_by_method = groupby(matches, lambda match: match.matched_result.method)

    output_dir = dashboard_output_dir()
    # Set by .github/workflows/pr-comparison.yml's "Generate comparison
    # dashboard" step to the Cloudflare Pages URL this run's "Deploy to
    # Cloudflare Pages" step will publish to next - known ahead of the deploy
    # itself since the branch name is deterministic from PR number + runner.
    site_base_url = os.environ.get("SKLBENCH_PR_COMPARE_SITE_URL", "").rstrip("/") or None

    table_html = detailed_results_table_html(
        "all",
        matches_by_method,
        baseline_label=lambda result: _branch_label(software_build_name(result.software_hash)),
        variant_label=_variant_label,
        failed_records=failed_records_for_table,
        unmatched_base_results=unmatched_base_results,
        unmatched_candidate_results=unmatched_variant_results,
        collapsible=False,
        variant_column_title="Variant",
        env_label=lambda result: _env_of(software_build_name(result.software_hash)),
        default_variant_filter=None,
        json_url_fn=hosted_viewer_url_fn(JSON_VIEWER_BASE_URL, json_viewer_url, site_base_url),
        profile_url_fn=hosted_viewer_url_fn(
            FLAMEGRAPH_VIEWER_BASE_URL, profile_viewer_url, site_base_url
        ),
    )

    commit_urls = {}
    for env, base_build, variant_build in env_groups:
        for build_name in (base_build, variant_build):
            software_hash = _first_source(by_build.get(build_name, []), failed_by_build.get(build_name, []))
            commit_urls[build_name] = (
                _sklearn_commit_url(software_hash) if software_hash is not None else None
            )

    commit_links = []
    for env, base_build, variant_build in env_groups:
        for build_name in (base_build, variant_build):
            label = escape(_branch_label(build_name))
            commit_url = commit_urls[build_name]
            if commit_url is None:
                commit_links.append(f"<li>{label}: <span class=\"muted\">commit unknown</span></li>")
            else:
                commit_links.append(f'<li>{label}: <a href="{escape(commit_url)}">view commit</a></li>')

    variant_label_html = escape(variant_branch_label)
    first_variant_commit_url = next((commit_urls[v] for _, _, v in env_groups if commit_urls.get(v)), None)
    if first_variant_commit_url is not None:
        variant_label_html = f'<a href="{escape(first_variant_commit_url)}">{variant_label_html}</a>'

    envs_note = ""
    if multi_env:
        env_names_html = ", ".join(f"<code>{escape(env)}</code>" for env, _, _ in env_groups)
        envs_note = f" Compared under {len(env_groups)} <dfn>pixi envs</dfn>: {env_names_html}. Use the env column filter to isolate one."

    about_html = f"""<section class="panel">
  <p>This page compares <code>{escape(base_branch_label)}</code> and {variant_label_html}, benchmarked
  back to back on the same self-hosted runner in one CI job. The exact commits
  are listed below.{envs_note}
  Each table row is one benchmark case (estimator, dataset, <dfn>hyperparameters</dfn>).
  <code><dfn>fit speedup</dfn></code> and <code><dfn>predict speedup</dfn></code> are relative to
  <code>{escape(base_branch_label)}</code>. Use the column filters to narrow down by estimator,
  dataset or branch name.</p>
</section>"""

    rows = [
        about_html,
        DATE_RANGE_TEMPLATE.render(date_range(results)),
        HARDWARE_TEMPLATE.render(summarize_hardware_env(read_env("hardware", hardware_hash))),
        '<section class="panel"><h2>scikit-learn commits</h2>'
        f'<ul class="compact">{"".join(commit_links)}</ul></section>',
        table_html or '<section class="empty">No comparable benchmark cases.</section>',
    ]

    title = (
        f"PR comparison: {env_groups[0][2]} vs {env_groups[0][1]}"
        if not multi_env
        else f"PR comparison: {variant_branch_label} vs {base_branch_label}"
    )
    html = BASE_TEMPLATE.render(
        title=title,
        # Published on its own, without the index page.
        home_url=None,
        rows=[f'<div class="page-row">{row}</div>' for row in rows],
    )

    output = output_dir / "pr_comparison.html"
    output.write_text(html)
    # The workflow copies `results/` to the site, next to the page.
    write_script_page(output_dir, "results/scripts")
    print(f"Dashboard written to {output}")

    # To publish one of dashboards/gen_*.py's other dashboards alongside this
    # comparison table for this PR-comparison run (against the same ephemeral
    # results/ this script just read), import and call its generate() here,
    # e.g.:
    #
    # from dashboards import gen_hgb_scalability_breakdown
    # gen_hgb_scalability_breakdown.generate(output_dir)
