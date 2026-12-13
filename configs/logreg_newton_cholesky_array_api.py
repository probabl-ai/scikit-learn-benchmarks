"""LogisticRegression(solver="newton-cholesky") on array API GPU devices,
against NumPy and PyTorch CPU baselines run in the same environment.

Written for scikit-learn#35535, which adds array API support to this solver.
In the GPU environments (`sklearn-dev-nvidia`, `skl-intel`, ...),
every case runs with plain NumPy, PyTorch on CPU, and each GPU implementation
the environment maps to. Elsewhere (e.g. `sklearn-pypi`, which CI uses to
validate configs), only the environment's own implementations run.

Binary and multinomial problems: the multinomial Hessian is
(n_classes * n_features)^2, so its shapes stay narrower than the binary ones
would allow.
"""

from math import ceil

from _utils.implementations import (
    ARRAY_API_CPU_IMPLEMENTATIONS,
    SKLEARN_IMPLEMENTATIONS,
    implementations_for_pixi_env,
)

from sklbench.config.utils import (
    filter_gpu_cases_if_unavailable,
    filter_unsupported_cases,
)

GPU_DEVICES = {"cuda", "xpu", "gpu", "mps"}

DATA_SHAPES = [
    {"n_samples": 1_000_000, "n_features": 20},
    {"n_samples": 200_000, "n_features": 100},
    {"n_samples": 50_000, "n_features": 300},
]
N_CLASSES = [2, 5]
DTYPES = ["float32", "float64"]


def _implementations() -> list[dict]:
    implementations = implementations_for_pixi_env()
    if any(implem.get("device") in GPU_DEVICES for implem in implementations):
        implementations = SKLEARN_IMPLEMENTATIONS + ARRAY_API_CPU_IMPLEMENTATIONS + implementations
    return implementations


def generate_cases() -> list[dict]:
    cases = []
    for implem in _implementations():
        for shape in DATA_SHAPES:
            for n_classes in N_CLASSES:
                for dtype in DTYPES:
                    cases.append({
                        "bench": {"n_runs": 5, "time_limit": 900},
                        "algorithm": {
                            "estimator": "LogisticRegression",
                            "estimator_params": {"solver": "newton-cholesky"},
                        },
                        "data": {
                            "source": "make_classification",
                            "generation_kwargs": {
                                **shape,
                                "n_informative": ceil(0.5 * shape["n_features"]),
                                "n_redundant": 0,
                                "n_classes": n_classes,
                            },
                            "order": "C",
                            "dtype": dtype,
                        },
                        "implementation": implem,
                    })

    cases = list(filter_gpu_cases_if_unavailable(cases))
    cases = list(filter_unsupported_cases(cases))
    return cases
