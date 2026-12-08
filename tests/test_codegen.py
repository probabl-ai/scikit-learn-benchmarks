"""The generated script of a case: what the orchestrator runs and the dashboards show."""

import ast
from datetime import datetime
from urllib.parse import parse_qs, urlsplit

import pytest

from sklbench.codegen import format_scripts, render, render_unformatted, script_hash
from sklbench.codegen.facts import inspect_estimator
from sklbench.config import EstimatorCase, HPTuningCase, load_cases_from_script
from sklbench.config.models.estimator import Algorithm
from sklbench.reporting.matching import BenchmarkRecord
from sklbench.runners.estimator.loading import wrapped_estimators
from sklbench.reporting.scripts import BANNERS, guess_facts, script_url, write_script_pages


FACTS = {"estimator_module": "some_library.linear_model", "accepts_random_state": True}


def _case(**estimator_params):
    return EstimatorCase(
        algorithm={"estimator": "Ridge", "estimator_params": estimator_params},
        data={"source": "make_regression", "generation_kwargs": {"n_samples": 400, "n_features": 5}},
        implementation={"library": "sklearn"},
    )


def _model_keywords(script, estimator):
    calls = [
        node
        for node in ast.walk(ast.parse(script))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == estimator
    ]
    (call,) = calls
    return {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in call.keywords
        if not isinstance(keyword.value, ast.Name)
    }


@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel", "skl-nvidia", "cuml"])
def test_every_estimator_case_gets_a_script_with_its_own_parameters(monkeypatch, pixi_env):
    for name in ("_oneapi_gpu_available", "_nvidia_gpu_available", "_mps_gpu_available"):
        monkeypatch.setattr(f"sklbench.config.utils.{name}", lambda: True)
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    cases = [
        case
        for case in load_cases_from_script("configs/all_models.py")
        if isinstance(case, EstimatorCase)
    ]
    assert cases

    # The facts of the datasets and of the environment, as for an old record.
    facts = [guess_facts(case, [], sklearn_version="1.9.1") | FACTS for case in cases]
    scripts = format_scripts([render_unformatted(*pair) for pair in zip(cases, facts)])
    for case, script in zip(cases, scripts):
        compile(script, "script.py", "exec")
        keywords = _model_keywords(script, case.algorithm.estimator)
        assert keywords == case.algorithm.estimator_params, case.name()


@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel"])
def test_every_search_case_gets_a_script_with_its_own_candidates(monkeypatch, pixi_env):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    cases = load_cases_from_script("configs/hptuning.py")
    assert cases and all(isinstance(case, HPTuningCase) for case in cases)

    facts = [guess_facts(case, [], sklearn_version="1.9.1") for case in cases]
    scripts = format_scripts([render_unformatted(*pair) for pair in zip(cases, facts)])
    for case, script in zip(cases, scripts):
        compile(script, "script.py", "exec")
        (candidates,) = [
            node.value
            for node in ast.parse(script).body
            if isinstance(node, ast.Assign) and node.targets[0].id == "candidates"
        ]
        assert ast.literal_eval(candidates) == case.hptuning.candidates, case.name()
        # The sweep of this config ties the number of splits to `n_jobs`.
        assert f"\nn_jobs = {case.hptuning.n_jobs}\n" in script
        assert "n_splits=n_jobs" in script and "n_jobs=n_jobs" in script
        keywords = _model_keywords(script, case.algorithm.estimator)
        assert keywords == case.algorithm.estimator_params, case.name()


def test_a_script_only_depends_on_the_case_and_its_facts():
    script = render(_case(alpha=2.0), FACTS)

    assert script == render(_case(alpha=2.0).json_dict(), dict(FACTS))
    assert script_hash(script) != script_hash(render(_case(alpha=3.0), FACTS))
    other_facts = {**FACTS, "accepts_random_state": False}
    assert script_hash(script) != script_hash(render(_case(alpha=2.0), other_facts))


def _record(case, runs=(), **fields):
    return BenchmarkRecord("hardware", "software", datetime.now(), {}, list(runs), raw_case=case, **fields)


def test_a_script_page_says_whether_it_shows_the_script_that_ran(tmp_path):
    case = _case(alpha=2.0).json_dict()
    ran = {"sha256": script_hash(render(case, FACTS)), "facts": FACTS}

    urls = {
        "ran": script_url(_record(case, script=ran)),
        "changed": script_url(_record(case, script={**ran, "sha256": "of older templates"})),
        "unrecorded": script_url(_record(case)),
    }
    write_script_pages(tmp_path)

    for status, url in urls.items():
        page = (tmp_path / url.split("#")[0]).read_text()
        assert BANNERS[status] in page and "Ridge" in page


def test_a_script_link_carries_the_environment_and_commit_of_its_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    envs = tmp_path / "results" / "software-envs"
    envs.mkdir(parents=True)
    (envs / "software.json").write_text('{"pixi_environment_name": "sklearn-mkl"}')
    case = _case(alpha=2.0).json_dict()
    script = {"sha256": "any", "facts": FACTS}
    repository = {"commit": "0123abc", "dirty": False}

    old, new = script_url(_record(case)), script_url(_record(case, script=script | {"repository": repository}))

    assert parse_qs(urlsplit(old).fragment) == {"env": ["sklearn-mkl"]}
    assert parse_qs(urlsplit(new).fragment) == {"env": ["sklearn-mkl"], "commit": ["0123abc"]}
    write_script_pages(tmp_path)
    assert (tmp_path / urlsplit(new).path).is_file()


def test_records_without_facts_get_the_facts_of_a_run(monkeypatch):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "sklearn-pypi")
    names = {
        case.algorithm.estimator
        for case in load_cases_from_script("configs/all_models.py")
        if isinstance(case, EstimatorCase)
    }
    assert names

    for name in names:
        case = _case().model_copy(update={"algorithm": Algorithm(estimator=name)})
        # These records are from when every fit went through the timing wrappers.
        timed = wrapped_estimators.get(("sklearn", name), "").startswith("instrumented_")
        assert guess_facts(case, runs=[]) == inspect_estimator("sklearn", name, timed), name
    # Wrappers don't all take the seed that the scikit-learn class takes.
    unseeded = guess_facts(_case(), runs=[{"random_state": {"estimator": None, "data": 0}}])
    assert not unseeded["accepts_random_state"]


def test_phase_timing_wrappers_are_opt_in():
    name = "HistGradientBoostingRegressor"
    assert inspect_estimator("sklearn", name)["estimator_module"].startswith("sklearn.")
    timed = inspect_estimator("sklearn", name, phase_timings=True)
    assert timed["estimator_module"].endswith("wrappers.instrumented_hgb")
    with pytest.raises(ValueError):
        inspect_estimator("sklearn", "Ridge", phase_timings=True)
