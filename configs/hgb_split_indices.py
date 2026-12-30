"""HistGradientBoosting on the workloads of `hgb_scalability.py`, on 1 thread and
with scikit-learn's default number of threads, to compare the phases of `fit`
between two scikit-learn builds.

`scripts/run_hgb_split_indices_ab.sh` alternates the two builds several times. To keep
their runs close in time, it only runs one group of `GROUPS` at a time, selected with
the environment variable `HGB_SPLIT_INDICES_GROUP`.
"""

import os
from pathlib import Path
import sys

from hgb_scalability import generate_cases as generate_scalability_cases


GROUPS = {
    "small": ["XS", "S-thin", "S", "M", "M-very-thin", "ames_housing", "amazon_employee_access"],
    "medium": ["L-thin", "L", "L-leaf255", "L-stumps", "kddcup09_churn"],
    "year_prediction_msd": ["year_prediction_msd"],
    "covtype": ["covtype"],
    "susy": ["susy"],
}

# Repeats of a case each time it runs, 5 for the others. The script runs each case
# several times.
N_RUNS = {
    "1": {"L-stumps": 2, "year_prediction_msd": 2, "covtype": 2, "susy": 1},
    "default": {"year_prediction_msd": 3, "covtype": 3, "susy": 3},
}


def _first_performance_cpu() -> int:
    """First logical CPU, among the P-cores on hybrid CPUs."""
    p_cores = Path("/sys/devices/cpu_core/cpus")
    cpus = p_cores.read_text() if p_cores.exists() else "0"
    return int(cpus.replace("-", ",").split(",")[0])


def _bench(name: str, threads: str) -> dict:
    bench = {"n_runs": N_RUNS[threads].get(name, 5)}
    if threads == "1":
        bench["env"] = {"OMP_NUM_THREADS": "1"}
        # macOS has no CPU affinity.
        if sys.platform != "darwin":
            bench["cpu_affinity"] = [_first_performance_cpu()]
    return bench


def _name(case: dict) -> str:
    return case["data"].get("id") or case["data"]["dataset"]


def generate_cases() -> list[dict]:
    group = os.environ.get("HGB_SPLIT_INDICES_GROUP")
    names = GROUPS[group] if group else [name for names in GROUPS.values() for name in names]
    # The cases of `hgb_scalability.py` only differ by their number of threads.
    workloads = {_name(case): case for case in generate_scalability_cases()}
    return [
        {
            **workloads[name],
            "bench": _bench(name, threads),
            "metadata": {**workloads[name]["metadata"], "threads": threads},
        }
        for name in names
        for threads in ("1", "default")
    ]
