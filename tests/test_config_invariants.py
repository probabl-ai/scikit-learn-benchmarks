"""Properties the benchmark configs must keep, whatever cases they define."""

import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

from dashboards.gen_cross_comparison import comparison_key
from sklbench.codegen import render_unformatted
from sklbench.codegen.facts import inspect_estimator
from sklbench.config import load_cases_from_script
from sklbench.reporting.matching import _case_without_bench
from sklbench.reporting.utils import stable_json


CONFIGS_DIR = Path("configs").resolve()
# As `dataset_facts` reads them from a data cache.
DATASET_FACTS = json.loads((Path(__file__).parent / "dataset_facts.json").read_text())


@pytest.fixture(autouse=True)
def every_gpu_is_available(monkeypatch):
    for name in ("_oneapi_gpu_available", "_nvidia_gpu_available", "_mps_gpu_available"):
        monkeypatch.setattr(f"sklbench.config.utils.{name}", lambda: True)


def _forget_config_modules():
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path and Path(path).resolve().is_relative_to(CONFIGS_DIR):
            del sys.modules[name]


@contextmanager
def _machine(n_cpus):
    """Configs read the core count at import time."""
    _forget_config_modules()
    with (
        mock.patch("os.cpu_count", lambda: n_cpus),
        mock.patch("os.sched_getaffinity", lambda pid: set(range(n_cpus)), create=True),
        mock.patch("psutil.cpu_count", lambda logical=True: n_cpus if logical else n_cpus // 2),
    ):
        try:
            yield
        finally:
            _forget_config_modules()


def _cases(monkeypatch, config, pixi_env):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    return load_cases_from_script(config)


def _identities(cases, key):
    return {
        key(SimpleNamespace(case=_case_without_bench(case.json_dict()))) for case in cases
    }


@pytest.mark.parametrize(
    "config, key",
    [
        ("configs/all_models.py", comparison_key),
        ("configs/all_models_16gb.py", comparison_key),
        # Each machine works out how many fits it runs at a time.
        ("configs/hptuning_all_models.py", lambda record: stable_json(record.case)),
    ],
)
@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel"])
def test_every_machine_runs_the_same_cases(monkeypatch, config, key, pixi_env):
    """Comparisons across machines can only compare what pairs up, so a case that
    depends on the machine silently vanishes from them."""
    with _machine(8):
        small = _identities(_cases(monkeypatch, config, pixi_env), key)
    with _machine(344):
        big = _identities(_cases(monkeypatch, config, pixi_env), key)

    assert small == big


@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel"])
def test_shipped_configs_have_no_duplicate_cases(monkeypatch, pixi_env):
    configs = [p for p in sorted(Path("configs").glob("*.py")) if not p.name.startswith("_")]
    assert configs
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", pixi_env)
    for config in configs:
        cases = [stable_json(case.json_dict()) for case in load_cases_from_script(config)]
        assert len(cases) == len(set(cases)), config


@pytest.mark.parametrize("pixi_env", ["sklearn-pypi", "intel", "skl-cpu"])
def test_all_models_16gb_is_a_subset_of_all_models(monkeypatch, pixi_env):
    """So results of machines with little RAM compare with everyone else's."""
    full = _identities(_cases(monkeypatch, "configs/all_models.py", pixi_env), comparison_key)
    small = _identities(_cases(monkeypatch, "configs/all_models_16gb.py", pixi_env), comparison_key)

    assert small < full


def test_cases_dont_depend_on_hash_randomization():
    """Randomly drawn hyper-parameters must be the same in every run, or cases
    from two runs stop pairing up."""
    script = (
        "import json; from sklbench.config import load_cases_from_script; "
        "print(json.dumps([c.json_dict() for c in load_cases_from_script('configs/all_models.py')], sort_keys=True))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PIXI_ENVIRONMENT_NAME": "sklearn-pypi", "PYTHONHASHSEED": seed},
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def _build_pipeline(case):
    """The pipeline of the script of a search, without running the search."""
    facts = inspect_estimator("sklearn", case.algorithm.estimator) | {
        "dataset": DATASET_FACTS[case.data.dataset],
        "sklearn_version": [1, 9],
    }
    script = ast.parse(render_unformatted(case, facts))
    declarations = (ast.Import, ast.ImportFrom, ast.FunctionDef)
    script.body = [node for node in script.body if isinstance(node, declarations)]
    namespace = {}
    exec(compile(script, "script.py", "exec"), namespace)
    build_pipeline = namespace["build_pipeline"]
    if build_pipeline.__code__.co_argcount:
        return build_pipeline(pd.DataFrame({"category": pd.Categorical(["a", "b"])}))
    return build_pipeline()


@pytest.mark.parametrize("config", ["configs/hptuning.py", "configs/hptuning_all_models.py"])
def test_search_candidates_are_parameters_of_the_pipeline(monkeypatch, config):
    """A mistyped parameter path would only fail once the benchmark runs."""
    for case in _cases(monkeypatch, config, "sklearn-pypi"):
        pipeline = _build_pipeline(case)
        for candidate in case.hptuning.all_candidates():
            pipeline.set_params(**candidate)
