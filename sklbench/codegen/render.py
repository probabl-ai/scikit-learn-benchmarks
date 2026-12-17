"""Renders a benchmark case into the stand-alone script that runs it.

`render` only reads the case and its `facts` (see `facts.py`): it imports none
of the benchmarked libraries. The templates don't care about line lengths,
ruff formats their output.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess as sp
import sysconfig
import tempfile

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from ..config import Case, EstimatorCase, HPTuningCase, validate_case
from .data import GENERATOR_MODULES, REPEAT, encoder_code, function, real_data_code, synthetic_data_code
from .facts import resolve_facts
from .literals import Code, call, expr, literal
from .tasks import estimator_to_task

_LINE_LENGTH = 88
_ENVIRONMENT = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


def format_scripts(scripts: list[str]) -> list[str]:
    """Formats with the ruff of the environment, in one call for all of them."""
    search_path = os.pathsep.join([sysconfig.get_path("scripts"), os.environ.get("PATH", "")])
    ruff = shutil.which("ruff", path=search_path)
    if ruff is None:
        raise RuntimeError("ruff is not installed in this environment")
    with tempfile.TemporaryDirectory(prefix="sklbench-format-") as directory:
        paths = [Path(directory) / f"{index}.py" for index in range(len(scripts))]
        for path, script in zip(paths, scripts):
            path.write_text(script, encoding="utf-8")
        # Isolated from any configuration file: a script must not depend on
        # where it is rendered.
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
            "phase_timings": case.algorithm.phase_timings,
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
    if isinstance(case, HPTuningCase):
        return _render_search(case, facts)
    return _render_estimator(case, facts)


def _config_call(implementation) -> tuple[str | None, str]:
    """The module whose `set_config` the script calls (None for no call),
    and the call."""
    module = None
    config = implementation.sklearn_context or {}
    if implementation.sklearnex_context is not None:
        module = "sklearnex"
        config = implementation.sklearnex_context | config
    elif implementation.sklearn_context is not None:
        module = "sklearn"
    return module, call("", f"{module}.set_config", [], config)


def _render_estimator(case: EstimatorCase, facts: dict) -> str:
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
        if data.source not in GENERATOR_MODULES:
            raise ValueError(f"Unknown {data.source} function for synthetic data generation")
        n_samples = data.generation_kwargs["n_samples"]
        generation_kwargs = data.generation_kwargs | {
            "n_samples": 2 * n_samples,
            "random_state": data_seed,
        }
        split_kwargs = {"train_size": n_samples, "test_size": n_samples, "random_state": data_seed}
        data_code = synthetic_data_code(data, implementation, facts)
        imports = {
            GENERATOR_MODULES[data.source]: [data.source],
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
        imports = {"sklbench_script_lib.helpers": ["load_data"]}
        template_data = {"load": call("X, y", "load_data", [], load_kwargs)}
        raw = "X"
    for module, names in data_code.imports.items():
        imports.setdefault(module, []).extend(names)

    config_module, set_config = _config_call(implementation)
    modules = set(data_code.modules)
    if config_module is not None:
        modules.add(config_module)

    imports.setdefault(facts["estimator_module"], []).append(estimator)
    imports.setdefault("sklbench_script_lib.helpers", []).extend(["Recorder", "busy_wait"])

    source_config = case.metadata.get("source_config")
    return _ENVIRONMENT.get_template("estimator.py.j2").render(
        title=case.name(),
        source_config=source_config,
        n_runs=case.bench.n_runs,
        estimator=estimator,
        imports=_import_groups(imports, modules),
        config_module=config_module,
        set_config=set_config,
        functions=data_code.functions,
        synthetic=synthetic,
        **template_data,
        raw=raw,
        preprocess=data_code.preprocess,
        describe=call(
            "data_desc", "recorder.describe_data", [raw, "X_train", "X_test"], data_code.describe_kwargs
        ),
        model=call("model", estimator, [], estimator_params),
        predict=facts.get("has_predict", True),
        watch_sklearnex_dispatch=implementation.library == "sklearnex",
        task=literal(task),
        seeds=literal({"estimator": estimator_seed, "data": data_seed}),
    )


def _render_search(case: HPTuningCase, facts: dict) -> str:
    data, hptuning = case.data, case.hptuning
    estimator = case.algorithm.estimator
    n_classes = facts["dataset"].get("n_classes")
    imports = {
        "sklearn.model_selection": ["GridSearchCV"],
        "sklearn.pipeline": ["Pipeline"],
        facts["estimator_module"]: [estimator],
        "sklbench_script_lib.helpers": ["Recorder", "capture_cv_task_times", "load_data"],
    }
    modules = set()

    encoder = encoder_code(data, estimator_to_task(estimator), facts, imports, modules)
    lines = list(encoder.lines)
    preprocessor = Code("encoder") if lines else "passthrough"
    if encoder.nystroem is not None:
        lines.append(encoder.nystroem)
        imports["sklearn.pipeline"].append("make_pipeline")
        preprocessor = Code("make_pipeline(encoder, nystroem)")
    lines.append(call("estimator", estimator, [], case.algorithm.estimator_params))
    steps = [("preprocessor", preprocessor), ("estimator", Code("estimator"))]
    pipeline = f"Pipeline({literal(steps)})"

    subsample = None
    if hptuning.max_samples is not None:
        imports["sklearn.model_selection"].append("train_test_split")
        keywords = {"train_size": hptuning.max_samples, "random_state": hptuning.random_state}
        if n_classes is not None:
            keywords["stratify"] = Code("y")
        subsample = call("X, _, y, _", "train_test_split", ["X", "y"], keywords)

    # A script names `n_jobs` when its number of splits follows it, or when
    # it works it out from the machine.
    named_n_jobs = hptuning.n_splits == "n_jobs" or hptuning.threads_per_fit is not None
    n_jobs = Code("n_jobs") if named_n_jobs else hptuning.n_jobs
    split_keywords = {"n_splits": n_jobs if hptuning.n_splits == "n_jobs" else hptuning.n_splits}
    if hptuning.cv == "kfold":
        splitter = "KFold" if n_classes is None else "StratifiedKFold"
        split_keywords |= {"shuffle": True, "random_state": hptuning.random_state}
    else:
        splitter = "ShuffleSplit" if n_classes is None else "StratifiedShuffleSplit"
        split_keywords |= {"test_size": hptuning.test_size, "random_state": hptuning.random_state}
    imports["sklearn.model_selection"].append(splitter)

    scorer = hptuning.scoring
    if scorer is None:
        scorer = "r2" if n_classes is None else "roc_auc" if n_classes == 2 else "roc_auc_ovr"
    elif scorer == "silhouette":
        # Not a scorer name of scikit-learn.
        imports["sklbench_script_lib.helpers"].append("silhouette")
        scorer = Code("silhouette")

    # The search runs on loky by default, with cpu_count() // n_jobs threads
    # per worker: the script only says what differs.
    parallel_keywords = {}
    if hptuning.joblib_backend != "loky":
        parallel_keywords["backend"] = hptuning.joblib_backend
    if hptuning.inner_max_num_threads is not None:
        parallel_keywords["inner_max_num_threads"] = hptuning.inner_max_num_threads
    parallel_config = expr("joblib.parallel_config", keywords=parallel_keywords) if parallel_keywords else None
    if parallel_config is not None or hptuning.threads_per_fit is not None:
        modules.add("joblib")

    config_module, set_config = _config_call(case.implementation)
    if config_module is not None:
        modules.add(config_module)

    drawn = hptuning.space is not None
    draw = None
    if drawn:
        imports["sklbench_script_lib.helpers"].append("draw_candidates")
        keywords = {"n_candidates": hptuning.n_candidates, "seed": hptuning.candidates_seed}
        draw = call("candidates", "draw_candidates", ["space"], keywords)

    return _ENVIRONMENT.get_template("hptuning.py.j2").render(
        title=case.name(),
        source_config=case.metadata.get("source_config"),
        n_runs=case.bench.n_runs,
        imports=_import_groups(imports, modules),
        config_module=config_module,
        set_config=set_config,
        build_pipeline=function("build_pipeline", "X" if encoder.uses_x else "", lines, pipeline),
        pipeline="build_pipeline(X)" if encoder.uses_x else "build_pipeline()",
        candidates=None if drawn else literal(hptuning.candidates),
        space=literal(hptuning.space) if drawn else None,
        draw=draw,
        load=call("X, y", "load_data", [], _present(data, ["source", "dataset", "id", "n_features"])),
        subsample=subsample,
        cv=call("cv", splitter, [], split_keywords),
        parallel_config=parallel_config,
        n_jobs=n_jobs,
        n_candidates=hptuning.candidate_count,
        n_jobs_value=hptuning.n_jobs,
        threads_per_fit=hptuning.threads_per_fit,
        scorer=literal(scorer),
    )


def script_hash(script: str) -> str:
    return hashlib.sha256(script.encode("utf-8")).hexdigest()
