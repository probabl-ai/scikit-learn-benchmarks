"""KMeans benchmarks from `_real_datasets.py` for array API GPU vs CPU, cuML,
and scikit-learn-intelex comparisons.

Written for scikit-learn#35676 (Array API support for KMeans).
In `sklearn-dev-nvidia` (and other sklearn array-API GPU envs), every KMeans
case runs on plain NumPy CPU as well as the environment's GPU implementations
(PyTorch CUDA, CuPy CUDA). In `sklearn-pypi`, `cuml`, and `intel`, only that
environment's own implementations run.
"""

from _real_datasets import generate_cases as generate_real_cases
from _utils.implementations import (
    SKLEARN_IMPLEMENTATIONS,
    implementations_for_pixi_env,
)

from sklbench.config.utils import (
    filter_cuml_supported_cases_if_needed,
    filter_gpu_cases_if_unavailable,
    filter_unsupported_cases,
)

GPU_DEVICES = {"cuda", "xpu", "gpu", "mps"}


def _implementations() -> list[dict]:
    implementations = implementations_for_pixi_env()
    if (
        any(implem.get("device") in GPU_DEVICES for implem in implementations)
        and all(implem.get("library") == "sklearn" for implem in implementations)
    ):
        implementations = SKLEARN_IMPLEMENTATIONS + implementations
    return implementations


def generate_cases() -> list[dict]:
    cases = []
    for implem in _implementations():
        real_cases = generate_real_cases(implem, max_tier="normal")
        cases += [
            case
            for case in real_cases
            if case["algorithm"]["estimator"] == "KMeans"
        ]

    for case in cases:
        case["bench"] = {"time_limit": 300, **case.get("bench", {}), "n_runs": 5}

    cases = list(filter_gpu_cases_if_unavailable(cases))
    cases = list(filter_cuml_supported_cases_if_needed(cases))
    cases = list(filter_unsupported_cases(cases))
    return cases
