"""Renders a benchmark case into the stand-alone script that runs it.

`render` only reads the case and its `facts` (see `facts.py`): it imports none
of the benchmarked libraries, so the script of a record can be rendered again
anywhere and compared, by hash, to the one that ran. The templates don't care
about line lengths, ruff formats their output.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess as sp
import sysconfig
import tempfile

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from ..config import Case, EstimatorCase, validate_case
from ..runners.estimator.tasks import estimator_to_task
from .data import REPEAT, real_data_code, synthetic_data_code
from .facts import resolve_facts
from .literals import call, literal

_LINE_LENGTH = 88
_ENVIRONMENT = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)
_SKLEARN_GENERATORS = [
    "make_blobs",
    "make_circles",
    "make_classification",
    "make_moons",
    "make_regression",
]
_GENERATOR_MODULES = dict.fromkeys(_SKLEARN_GENERATORS, "sklearn.datasets") | dict.fromkeys(
    ["make_trees_classification_data", "make_trees_regression_data"],
    "sklbench.runners.datasets.synthetic",
)


def format_scripts(scripts: list[str]) -> list[str]:
    """Formats with the ruff of the environment, in one call for all of them:
    the dashboards format thousands of scripts."""
    search_path = os.pathsep.join([sysconfig.get_path("scripts"), os.environ.get("PATH", "")])
    ruff = shutil.which("ruff", path=search_path)
    if ruff is None:
        raise RuntimeError("ruff is not installed in this environment")
    with tempfile.TemporaryDirectory(prefix="sklbench-format-") as directory:
        paths = [Path(directory) / f"{index}.py" for index in range(len(scripts))]
        for path, script in zip(paths, scripts):
            path.write_text(script, encoding="utf-8")
        # Isolated from any configuration file: the hash of a script must
        # not depend on where it is rendered.
        options = ["--isolated", "--no-cache", "--quiet", f"--line-length={_LINE_LENGTH}"]
        sp.run([ruff, "format", *options, directory], check=True, capture_output=True)
        return [path.read_text(encoding="utf-8") for path in paths]


def _import_groups(imports: dict[str, list[str]], modules: set[str]) -> list[list[str]]:
    """Import lines sorted like isort does, the ones of this package last."""
    lines = {
        module: f"from {module} import {', '.join(sorted(names))}"
        for module, names in sorted(imports.items())
        if names
    }
    third_party = [line for module, line in lines.items() if not module.startswith("sklbench.")]
    first_party = [line for module, line in lines.items() if module.startswith("sklbench.")]
    third_party = [f"import {module}" for module in sorted(modules)] + third_party
    return [group for group in (third_party, first_party) if group]


def _present(section, fields: list[str]) -> dict:
    """The fields of a case section that differ from their default."""
    values = section.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    return {field: values[field] for field in fields if field in values}


def case_facts(case: Case) -> dict:
    """Resolves the facts of `case` in the current environment."""
    return resolve_facts(
        {
            "library": case.implementation.library,
            "estimator": case.algorithm.estimator,
            "data": case.data.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
            "data_library": case.implementation.data_library,
            "device": case.implementation.device,
        }
    )


def render(case: Case | dict, facts: dict) -> str:
    (script,) = format_scripts([render_unformatted(case, facts)])
    return script


def render_unformatted(case: Case | dict, facts: dict) -> str:
    if isinstance(case, dict):
        case = validate_case(case)
    if not isinstance(case, EstimatorCase):
        raise TypeError(f"No script template for {type(case).__name__}")

    data, implementation = case.data, case.implementation
    estimator = case.algorithm.estimator
    estimator_params = dict(case.algorithm.estimator_params)
    task = estimator_to_task(estimator)
    synthetic = data.generation_kwargs is not None

    # Each repeat gets its own seeds, unless the case sets them.
    estimator_seed = estimator_params.get("random_state")
    if "random_state" not in estimator_params and facts["accepts_random_state"]:
        estimator_seed = estimator_params["random_state"] = REPEAT
    seeded_kwargs = data.generation_kwargs if synthetic else data.split_kwargs
    data_seed = seeded_kwargs.get("random_state", REPEAT)

    if synthetic:
        if data.source not in _GENERATOR_MODULES:
            raise ValueError(f"Unknown {data.source} function for synthetic data generation")
        n_samples = data.generation_kwargs["n_samples"]
        generation_kwargs = data.generation_kwargs | {
            "n_samples": 2 * n_samples,
            "random_state": data_seed,
        }
        split_kwargs = {"train_size": n_samples, "test_size": n_samples, "random_state": data_seed}
        data_code = synthetic_data_code(data, implementation, facts)
        imports = {
            _GENERATOR_MODULES[data.source]: [data.source],
            "sklearn.model_selection": ["train_test_split"],
        }
        template_data = {
            "generate": call("X, y", data.source, [], generation_kwargs),
            "split": call(
                "X_train, X_test, y_train, y_test", "train_test_split", ["X", "y"], split_kwargs
            ),
        }
        # The generated train set, before its conversion.
        raw = "X_raw" if data_code.preprocess else "X_train"
    else:
        data_code = real_data_code(data, implementation, task, facts)
        load_kwargs = _present(data, ["source", "dataset", "id", "n_features"])
        imports = {"sklbench.runners.script_helpers": ["load_data"]}
        template_data = {"load": call("X, y", "load_data", [], load_kwargs)}
        raw = "X"
    for module, names in data_code.imports.items():
        imports.setdefault(module, []).extend(names)

    config_module = None
    config = implementation.sklearn_context or {}
    if implementation.sklearnex_context is not None:
        config_module = "sklearnex"
        config = implementation.sklearnex_context | config
    elif implementation.sklearn_context is not None:
        config_module = "sklearn"
    modules = set(data_code.modules)
    if config_module is not None:
        modules.add(config_module)

    imports.setdefault(facts["estimator_module"], []).append(estimator)
    imports.setdefault("sklbench.runners.script_helpers", []).extend(
        ["Recorder", "describe_data", "quality_metrics"]
    )

    source_config = case.metadata.get("source_config")
    return _ENVIRONMENT.get_template("estimator.py.j2").render(
        title=case.name(),
        source_config=source_config,
        n_runs=case.bench.n_runs,
        estimator=estimator,
        imports=_import_groups(imports, modules),
        config_module=config_module,
        set_config=call("", f"{config_module}.set_config", [], config),
        functions=data_code.functions,
        synthetic=synthetic,
        **template_data,
        raw=raw,
        preprocess=data_code.preprocess,
        describe=call(
            "data_desc", "describe_data", [raw, "X_train", "X_test"], data_code.describe_kwargs
        ),
        model=call("model", estimator, [], estimator_params),
        watch_sklearnex_dispatch=implementation.library == "sklearnex",
        task=literal(task),
        seeds=literal({"estimator": estimator_seed, "data": data_seed}),
    )


def script_hash(script: str) -> str:
    return hashlib.sha256(script.encode("utf-8")).hexdigest()


def script_record(case: Case) -> dict | None:
    """What a result record keeps about the script that ran: enough to render
    it again and to tell whether the templates changed since. None for the
    cases that still run through a runner module."""
    if not isinstance(case, EstimatorCase):
        return None
    facts = case_facts(case)
    return {"sha256": script_hash(render(case, facts)), "facts": facts}
