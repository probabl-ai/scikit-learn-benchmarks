"""KMeans benchmarks from `_real_datasets.py` for array API GPU vs CPU, cuML,
and scikit-learn-intelex comparisons.

Written for scikit-learn#35676 (Array API support for KMeans).
Each Pixi environment runs its own implementations: PyTorch CUDA and CuPy CUDA
in `sklearn-dev-nvidia`, NumPy CPU in `sklearn-pypi`, cuML CUDA in `cuml`, and
scikit-learn-intelex CPU in `intel`.
"""

from _real_datasets import generate_cases as generate_real_cases
from _utils.implementations import implementations_for_pixi_env

from sklbench.config.utils import (
    filter_cuml_supported_cases_if_needed,
    filter_gpu_cases_if_unavailable,
)


def generate_cases() -> list[dict]:
    cases = []
    for implem in implementations_for_pixi_env():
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
    # Not `filter_unsupported_cases`: it drops every KMeans case on an
    # array API implementation, which is exactly what this branch measures.
    return cases
