import os
from copy import deepcopy
from itertools import product
from typing import Iterable

from .common import _merge_dicts


def with_implementations(cases: Iterable[dict], implementations: Iterable[dict]):
    return [
        _merge_dicts(case, {"implementation": implementation})
        for case, implementation in product(cases, implementations)
    ]


SKLEARN_IMPLEMENTATIONS = [{"library": "sklearn"}]


ARRAY_API_CPU_IMPLEMENTATIONS = [
    {
        "library": "sklearn",
        "device": "cpu",
        "data_library": "torch",
        "sklearn_context": {"array_api_dispatch": True},
    }
]


ARRAY_API_INTEL_IMPLEMENTATIONS = [
    {
        "library": "sklearn",
        "device": "xpu",
        "data_library": "torch",
        "sklearn_context": {"array_api_dispatch": True},
    },
    {
        "library": "sklearn",
        "device": "gpu",
        "data_library": "dpnp",
        "sklearn_context": {"array_api_dispatch": True},
    },
]


ARRAY_API_MPS_IMPLEMENTATIONS = [
    {
        "library": "sklearn",
        "device": "mps",
        "data_library": "torch",
        "sklearn_context": {"array_api_dispatch": True},
    }
]


ARRAY_API_NVIDIA_IMPLEMENTATIONS = [
    {
        "library": "sklearn",
        "device": "cuda",
        "data_library": "torch",
        "sklearn_context": {"array_api_dispatch": True},
    },
    {
        "library": "sklearn",
        "device": "cuda",
        "data_library": "cupy",
        "sklearn_context": {"array_api_dispatch": True},
    },
]


SKLEARNEX_CPU_IMPLEMENTATION = {
    "library": "sklearnex",
    "device": "cpu",
    "sklearnex_context": {
        # TODO? allow to measure cases with fallbacks?
        "allow_fallback_to_host": False,
        "allow_sklearn_after_onedal": False,
    },
}


SKLEARNEX_GPU_IMPLEMENTATION = {
    "library": "sklearnex",
    "device": "gpu",
    "data_library": "dpnp",
    "sklearnex_context": {
        "array_api_dispatch": True,
        "allow_fallback_to_host": False,
        "allow_sklearn_after_onedal": False,
    },
}


CUML_IMPLEMENTATION = {
    "library": "cuml",
    "device": "cuda",
}


# Third-party gradient boosting libraries, alongside the scikit-learn of the
# same env (see configs/gbdt_pareto.py).
GBDT_IMPLEMENTATIONS = [
    {"library": "sklearn"},
    {"library": "xgboost"},
    {"library": "lightgbm"},
    {"library": "catboost"},
]


PIXI_TO_IMPLEMENTATIONS = {
    "sklearn-pypi": SKLEARN_IMPLEMENTATIONS,
    "sklearn-pypi-freethreading": SKLEARN_IMPLEMENTATIONS,
    "sklearn-cf-default": SKLEARN_IMPLEMENTATIONS,
    "sklearn-cf-libgomp-openblas": SKLEARN_IMPLEMENTATIONS,
    "sklearn-cf-libomp-openblas": SKLEARN_IMPLEMENTATIONS,
    "sklearn-cf-libomp-openblas-omp": SKLEARN_IMPLEMENTATIONS,
    "sklearn-cf-mkl": SKLEARN_IMPLEMENTATIONS,
    "sklearn-dev": SKLEARN_IMPLEMENTATIONS,
    "sklearn-dev-libomp": SKLEARN_IMPLEMENTATIONS,
    "sklearn-dev-mkl": SKLEARN_IMPLEMENTATIONS,
    "sklearn-dev-freethreading": SKLEARN_IMPLEMENTATIONS,
    # Source-built scikit-learn on the CUDA host, exercising the array-API
    # (torch and cupy) implementations.
    "sklearn-dev-nvidia": ARRAY_API_NVIDIA_IMPLEMENTATIONS,
    "skl-cpu": ARRAY_API_CPU_IMPLEMENTATIONS,
    "skl-intel": ARRAY_API_INTEL_IMPLEMENTATIONS,
    "skl-nvidia": ARRAY_API_NVIDIA_IMPLEMENTATIONS,
    "skl-mps": ARRAY_API_MPS_IMPLEMENTATIONS,
    "intel": [SKLEARNEX_CPU_IMPLEMENTATION, SKLEARNEX_GPU_IMPLEMENTATION],
    "cuml": [CUML_IMPLEMENTATION],
    "gbdt": GBDT_IMPLEMENTATIONS,
    "gbdt-cf": GBDT_IMPLEMENTATIONS,
}


def pixi_env_runs_sklearn_on_openblas() -> bool:
    pixi_env = os.environ.get("PIXI_ENVIRONMENT_NAME", "")
    implementations = PIXI_TO_IMPLEMENTATIONS.get(pixi_env, [])
    return (
        bool(implementations)
        and "mkl" not in pixi_env
        and all(implem["library"] == "sklearn" for implem in implementations)
    )


def implementations_for_pixi_env() -> list[dict]:
    pixi_env = os.environ.get("PIXI_ENVIRONMENT_NAME")
    if pixi_env is None:
        raise ValueError(
            "PIXI_ENVIRONMENT_NAME is not set; load this config through "
            "`pixi run -e <env> ...`."
        )

    implementations = PIXI_TO_IMPLEMENTATIONS.get(pixi_env)
    if implementations is None:
        known_envs = ", ".join(sorted(PIXI_TO_IMPLEMENTATIONS))
        raise ValueError(
            f"Unsupported PIXI_ENVIRONMENT_NAME={pixi_env!r}. "
            f"Expected one of: {known_envs}."
        )

    return deepcopy(implementations)
