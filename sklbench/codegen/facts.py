"""What rendering a script needs to know about an estimator class, and that
only an import of the benchmarked library can tell.

Resolved in a subprocess, so the orchestrator itself never imports the
benchmarked libraries (thread pools, GPU contexts), and recorded next to the
script hash, so a record can be rendered again without those libraries.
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


def inspect_estimator(library: str, estimator: str) -> dict:
    from ..runners.estimator import loading

    wrapped = loading.wrapped_estimators.get((library, estimator))
    estimator_class = loading.get_estimator(library, estimator)
    if wrapped is not None:
        wrapper_module = wrapped.rsplit(".", 1)[0]
        module = f"{loading.__package__}.wrappers.{wrapper_module}"
    else:
        module = public_module(library, estimator, estimator_class)

    try:
        accepts_random_state = "random_state" in inspect.signature(estimator_class).parameters
    except (TypeError, ValueError):
        accepts_random_state = False
    return {"estimator_module": module, "accepts_random_state": accepts_random_state}


@lru_cache(maxsize=None)
def _resolve(library: str, estimator: str) -> str:
    result = sp.run(
        [sys.executable, "-m", __spec__.name, library, estimator],
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Unable to inspect {library} {estimator}:\n{result.stderr.strip()}"
        )
    return result.stdout.splitlines()[-1]


def resolve_facts(library: str, estimator: str) -> dict:
    return json.loads(_resolve(library, estimator))


if __name__ == "__main__":
    print(json.dumps(inspect_estimator(*sys.argv[1:])))
