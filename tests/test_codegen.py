"""The generated script of a case: what the orchestrator runs and the dashboards show."""

import ast
from datetime import datetime
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from sklbench.codegen import format_scripts, render, render_unformatted, script_hash
from sklbench.codegen.facts import inspect_estimator
from sklbench.config import EstimatorCase, HPTuningCase, load_cases_from_script
from sklbench.reporting.matching import BenchmarkRecord
from sklbench.reporting.scripts import script_url, write_script_page


FACTS = {"estimator_module": "some_library.linear_model", "accepts_random_state": True}
# As `dataset_facts` reads them from a data cache.
DATASET_FACTS = json.loads((Path(__file__).parent / "dataset_facts.json").read_text())


def _case(**estimator_params):
    return EstimatorCase(
        algorithm={"estimator": "Ridge", "estimator_params": estimator_params},
        data={"source": "make_regression", "generation_kwargs": {"n_samples": 400, "n_features": 5}},
        implementation={"library": "sklearn"},
    )


def _facts(case):
    """Facts like the ones of a run, without its libraries and data cache."""
    facts = dict(FACTS)
    if case.data.generation_kwargs is None:
        facts["dataset"] = DATASET_FACTS[case.data.dataset]
    if case.data.preprocessing_kind == "linear":
        facts["sklearn_version"] = [1, 9]
    if case.implementation.data_library == "torch":
        facts["torch_max_float"] = "float32" if case.implementation.device == "mps" else "float64"
    return facts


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


@pytest.mark.parametrize(
    "config, pixi_env",
    [
        ("configs/all_models.py", "sklearn-pypi"),
        ("configs/all_models.py", "intel"),
        ("configs/all_models.py", "skl-nvidia"),
        ("configs/all_models.py", "cuml"),
        ("configs/gbdt_pareto.py", "gbdt"),
    ],
)
def test_every_estimator_case_gets_a_script_with_its_own_parameters(monkeypatch, config, pixi_env):
    for name in ("_oneapi_gpu_available", "_nvidia_gpu_available", "_mps_gpu_available"):
        monkeypatch.setattr(f"sklbench.config.utils.{name}", lambda: True)
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    cases = [
        case
        for case in load_cases_from_script(config)
        if isinstance(case, EstimatorCase)
    ]
    assert cases

    scripts = format_scripts([render_unformatted(case, _facts(case)) for case in cases])
    for case, script in zip(cases, scripts):
        compile(script, "script.py", "exec")
        keywords = _model_keywords(script, case.algorithm.estimator)
        assert keywords == case.algorithm.estimator_params, case.name()


def test_cupy_scripts_wait_for_the_copies_before_timing_fit(monkeypatch):
    monkeypatch.setattr("sklbench.config.utils._nvidia_gpu_available", lambda: True)
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "skl-nvidia")
    cases = [
        case
        for case in load_cases_from_script("configs/all_models.py")
        if case.implementation.data_library == "cupy"
    ]
    assert cases

    for case in cases:
        script = render_unformatted(case, _facts(case))
        last_copy = script.rindex("cupy.array(")
        assert last_copy < script.index(".synchronize()") < script.index("model.fit("), case.name()


@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel"])
def test_every_search_case_gets_a_script_with_its_own_candidates(monkeypatch, pixi_env):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    cases = load_cases_from_script("configs/hptuning.py")
    assert cases and all(isinstance(case, HPTuningCase) for case in cases)

    scripts = format_scripts([render_unformatted(case, _facts(case)) for case in cases])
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


def test_a_search_over_a_space_draws_its_candidates_in_the_script(monkeypatch):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "sklearn-pypi")
    cases = load_cases_from_script("configs/hptuning_all_models.py")
    assert cases and all(case.hptuning.space is not None for case in cases)

    scripts = format_scripts([render_unformatted(case, _facts(case)) for case in cases])
    for case, script in zip(cases, scripts):
        compile(script, "script.py", "exec")
        assignments = {
            node.targets[0].id: node.value
            for node in ast.parse(script).body
            if isinstance(node, ast.Assign)
        }
        assert ast.literal_eval(assignments["space"]) == case.hptuning.space, case.name()
        draw = assignments["candidates"]
        keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in draw.keywords}
        assert keywords == {"n_candidates": case.hptuning.n_candidates, "seed": 0}, case.name()
        # The point of the space: a script someone can read.
        assert len(script.splitlines()) < 200, case.name()


def test_a_script_only_depends_on_the_case_and_its_facts():
    script = render(_case(alpha=2.0), FACTS)

    assert script == render(_case(alpha=2.0).json_dict(), dict(FACTS))
    assert script_hash(script) != script_hash(render(_case(alpha=3.0), FACTS))
    other_facts = {**FACTS, "accepts_random_state": False}
    assert script_hash(script) != script_hash(render(_case(alpha=2.0), other_facts))


def _record(**fields):
    return BenchmarkRecord("hardware", "software", datetime.now(), fields.pop("case", {}), [], **fields)


def test_a_script_link_names_the_script_and_how_its_record_ran_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    envs = tmp_path / "results" / "software-envs"
    envs.mkdir(parents=True)
    (envs / "software.json").write_text('{"pixi_environment_name": "sklearn-mkl"}')
    script = {"sha256": "0123"}
    repository = {"commit": "0123abc", "dirty": False}

    record = _record(script=script, repository=repository, case={"env": {"OMP_NUM_THREADS": "8"}}, cpu_affinity=[0, 2])
    url = urlsplit(script_url(record))

    assert parse_qs(url.fragment) == {
        "sha": ["0123"],
        "env": ["sklearn-mkl"],
        "vars": ["OMP_NUM_THREADS=8"],
        "cpus": ["0,2"],
        "commit": ["0123abc"],
    }
    write_script_page(tmp_path, "https://example.org/results/scripts")
    assert "https://example.org/results/scripts" in (tmp_path / url.path).read_text()
    # A record from before the scripts were saved.
    assert script_url(_record()) is None


def test_phase_timing_wrappers_are_opt_in():
    name = "HistGradientBoostingRegressor"
    assert inspect_estimator("sklearn", name)["estimator_module"].startswith("sklearn.")
    timed = inspect_estimator("sklearn", name, phase_timings=True)
    assert timed["estimator_module"].endswith("wrappers.instrumented_hgb")
    with pytest.raises(ValueError):
        inspect_estimator("sklearn", "Ridge", phase_timings=True)


def test_an_estimator_without_predict_is_only_timed_on_fit():
    assert inspect_estimator("sklearn", "Ridge")["has_predict"]
    assert not inspect_estimator("sklearn", "HDBSCAN")["has_predict"]

    with_predict = render(_case(), FACTS)
    without_predict = render(_case(), {**FACTS, "has_predict": False})
    assert "model.predict(" in with_predict and '"predict": predict_time' in with_predict
    assert "predict_time" not in without_predict and "model.predict(" not in without_predict
    compile(without_predict, "script.py", "exec")
