"""`configs/hptuning.py` with threads as the outer workers of the search.

Meant for free-threaded Python (`sklearn-dev-freethreading`). With joblib built
from joblib/joblib#1871, each thread worker limits its own BLAS and OpenMP
threads, like loky workers do.
"""

import configs.hptuning as hptuning

from sklbench.config import HPTuningCase


def generate_cases() -> list[HPTuningCase]:
    return [
        case.model_copy(update={
            "hptuning": case.hptuning.model_copy(update={"joblib_backend": "threading"}),
        })
        for case in hptuning.generate_cases()
    ]
