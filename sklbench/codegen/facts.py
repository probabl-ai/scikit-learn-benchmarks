"""What rendering a script needs to know and that only the environment of the
benchmark can tell: about the estimator class, the dataset in the cache, the
scikit-learn version and the device.

Resolved in a subprocess, so the orchestrator itself never imports the
benchmarked libraries (thread pools, GPU contexts).
"""

from functools import lru_cache
import importlib
import inspect
import json
import subprocess as sp
import sys


def public_module(library: str, estimator: str, estimator_class) -> str:
    """The shallowest module of `library` that exports the class."""
    queue = [library]
    while queue:
        module_name = queue.pop(0)
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if getattr(module, estimator, None) is estimator_class:
            return module_name
        queue += [f"{module_name}.{name}" for name in getattr(module, "__all__", [])]
    return estimator_class.__module__


def inspect_estimator(library: str, estimator: str, phase_timings: bool = False) -> dict:
    from . import estimators as loading

    wrapped = loading.wrapper_of(library, estimator, phase_timings)
    estimator_class = loading.get_estimator(library, estimator, phase_timings)
    if wrapped is not None:
        wrapper_module = wrapped.rsplit(".", 1)[0]
        module = f"{loading.WRAPPERS_PACKAGE}.{wrapper_module}"
    else:
        module = public_module(library, estimator, estimator_class)

    try:
        accepts_random_state = "random_state" in inspect.signature(estimator_class).parameters
    except (TypeError, ValueError):
        accepts_random_state = False
    return {
        "estimator_module": module,
        "accepts_random_state": accepts_random_state,
        # False for the clusterers that only label their training set (DBSCAN, HDBSCAN).
        "has_predict": hasattr(estimator_class, "predict"),
    }


def inspect_case(request: dict) -> dict:
    """`request` has the `library`, `estimator`, `data` section,
    `data_library` and `device` of the case."""
    facts = inspect_estimator(
        request["library"], request["estimator"], request.get("phase_timings", False)
    )
    data = request["data"]
    if data.get("generation_kwargs") is None:
        from sklbench_script_lib.datasets import dataset_facts

        fields = {key: data.get(key) for key in ("dataset", "source", "id")}
        facts["dataset"] = dataset_facts(**fields)
    if data.get("preprocessing_kind") == "linear":
        import sklearn

        # TargetEncoder and Nystroem changed in 1.9.
        facts["sklearn_version"] = [int(part) for part in sklearn.__version__.split(".")[:2]]
    if request["data_library"] == "torch":
        # What the array API dispatch of scikit-learn uses to pick a dtype:
        # some devices (MPS) have no float64.
        from sklearn.externals.array_api_compat import torch as xp_torch
        from sklearn.utils._array_api import _max_precision_float_dtype

        max_float = _max_precision_float_dtype(xp_torch, request["device"])
        facts["torch_max_float"] = str(max_float).removeprefix("torch.")
    return facts


@lru_cache(maxsize=None)
def _resolve(request: str) -> str:
    result = sp.run(
        [sys.executable, "-m", __spec__.name, request],
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Unable to inspect {request}:\n{result.stderr.strip()}")
    return result.stdout.splitlines()[-1]


def resolve_facts(request: dict) -> dict:
    return json.loads(_resolve(json.dumps(request)))


if __name__ == "__main__":
    print(json.dumps(inspect_case(json.loads(sys.argv[1]))))
