import json
import os
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

import psutil

from ..codegen import case_facts, render
from ..config import Case, EstimatorCase, HPTuningCase


PY_SPY_NO_CHILD_PROCESS_ERROR = "Error: No child process (os error 10)"


def runner_env(bench_case: Case) -> dict[str, str]:
    """Subprocess environment for running `bench_case`.

    Merges `bench.env` on top of the ambient environment - e.g. capping
    OMP_NUM_THREADS for KMeans cases on many-core machines, where letting
    OpenMP spin up as many threads as there are cores has been observed to
    crash (segfault / heap corruption) during joblib/OpenMP nested
    parallelism. Must be set before the runner subprocess's Python
    interpreter (and the native libraries it loads) starts.
    """
    if not bench_case.bench.env:
        return os.environ.copy()
    return {**os.environ, **bench_case.bench.env}


def _n_jobs(bench_case: Case) -> int:
    """Effective thread/process parallelism the benchmarked run will use.

    Falls back to `os.cpu_count()` for `n_jobs <= 0` (joblib/sklearn's
    "use all cores" convention), so the py-spy rate policy below reacts to
    actual parallelism rather than the literal sentinel value.
    """
    n_jobs = 1
    if isinstance(bench_case, EstimatorCase):
        n_jobs = bench_case.algorithm.estimator_params.get("n_jobs", 1)
    elif isinstance(bench_case, HPTuningCase):
        n_jobs = None
    if not n_jobs or n_jobs <= 0:
        return os.cpu_count() or 1
    return n_jobs


def py_spy_rate(bench_case: Case) -> int:
    """py-spy sampling rate (Hz), lowered as `n_jobs` grows.

    High-`n_jobs` cases push more threads through py-spy's ptrace-based
    per-tick stack walk, which can trigger a scheduler-churn feedback loop
    that makes profiling fall pathologically behind real time (see
    https://github.com/cakedev0/scikit-learn/issues/14). Lowering the rate
    keeps profiling overhead bounded on those cases.
    """
    n_jobs = _n_jobs(bench_case)
    if n_jobs < 5:
        return 100
    elif n_jobs <= 20:
        return 30
    else:
        return 15


def filter_py_spy_stderr(stderr: str) -> tuple[str, bool]:
    lines = stderr.splitlines()
    filtered_lines = [
        line
        for line in lines
        if line.strip() != PY_SPY_NO_CHILD_PROCESS_ERROR
    ]
    return "\n".join(filtered_lines).strip(), len(filtered_lines) != len(lines)


def _kill_process_tree(pid: int) -> None:
    """Kill `pid` and all its descendants.

    `Popen.kill()` alone only kills the immediate child. Runner subprocesses
    spawn their own descendants (joblib/loky workers, or py-spy's tracked
    runner grandchild), which inherit the parent's stdout/stderr pipe file
    descriptors. If those descendants are still alive - e.g. stuck in a
    genuine nested-parallelism deadlock in the benchmarked case - they keep
    the pipe's write end open, and the `communicate()` call after `kill()`
    blocks forever waiting for EOF even though the intended process is dead.
    Snapshot the tree before killing anything: once the parent exits,
    orphaned children reparent and `children(recursive=True)` on a dead pid
    would miss them.
    """
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = [*parent.children(recursive=True), parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=10)


def pin_process_affinity(pid: int, cores: list[int]) -> None:
    """Pin process `pid` to `cores` (CPU ids).

    Uses `psutil`, which sets the same OS-level affinity mask on both Linux
    and Windows - unlike the `taskset` CLI it replaces, which is Linux-only.
    Not supported on macOS: `psutil.Process` doesn't even define
    `cpu_affinity` there, so this raises `AttributeError` rather than
    silently no-op'ing (macOS has no underlying API to pin a process to a
    specific core in the first place - see `psutil.Process.cpu_affinity`'s
    own docs). Configs that set `bench.cpu_affinity` are responsible for not
    doing so on platforms where it isn't supported, e.g.
    `configs/smoke_check_test.py`'s `sys.platform != "darwin"` guard.
    """
    psutil.Process(pid).cpu_affinity(cores)


def generate_runner_command(
    bench_case: Case,
    run_dir: Path,
    n_runs: int,
    output_jsonl: Path,
    py_spy_output: Path | None = None,
    cprofile_output: Path | None = None,
) -> list[str]:
    """Writes what the command runs to `run_dir`: the generated script of an
    estimator case, or the case file handed to the runner module of the
    other ones."""
    if isinstance(bench_case, EstimatorCase):
        script_file = run_dir / "script.py"
        script_file.write_text(render(bench_case, case_facts(bench_case)), encoding="utf-8")
        target = [str(script_file)]
    else:
        case_file = run_dir / "case.json"
        case_file.write_text(json.dumps(bench_case.json_dict()), encoding="utf-8")
        target = ["-m", bench_case.runner_module, "--case-file", str(case_file)]
    runner_command = [
        sys.executable,
        *target,
        "--n-runs",
        str(n_runs),
        "--output-jsonl",
        str(output_jsonl),
    ]

    if cprofile_output is not None:
        runner_command += ["--cprofile-output", str(cprofile_output)]

    if py_spy_output is not None:
        native_flag = ["--native"] if bench_case.bench.py_spy_native else []
        return [
            "py-spy",
            "record",
            *native_flag,
            "--rate",
            str(py_spy_rate(bench_case)),
            "--format",
            "raw",
            "-o",
            str(py_spy_output),
            "--",
        ] + runner_command

    return runner_command


def parse_runner_jsonl(output_jsonl: Path) -> list[dict]:
    rows = []
    if not output_jsonl.exists():
        return rows
    with output_jsonl.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_runner_from_case(
    bench_case: Case,
    py_spy_output: Path | None = None,
    cprofile_output: Path | None = None,
    n_runs_override: int | None = None,
    timeout_override: float | None = None,
) -> tuple[int, list[dict], dict | None]:
    n_runs = n_runs_override if n_runs_override is not None else bench_case.bench.n_runs
    bench_time_limit = (
        timeout_override if timeout_override is not None else bench_case.bench.time_limit
    )
    # Isolation only applies to the normal timed run, not the reduced-n_runs
    # py-spy/cProfile passes (`n_runs_override` is only ever set alongside
    # one of these) - those profile a single process's behavior on purpose.
    if (
        bench_case.bench.subprocess_per_repeat
        and py_spy_output is None
        and cprofile_output is None
    ):
        return _run_isolated_repeats(bench_case, n_runs, bench_time_limit)
    return _run_runner_once(
        bench_case, n_runs, bench_time_limit, py_spy_output, cprofile_output
    )


def _run_isolated_repeats(
    bench_case: Case,
    n_runs: int,
    bench_time_limit: float,
) -> tuple[int, list[dict], dict | None]:
    """Run `n_runs` repeats of `bench_case` as `n_runs` separate one-repeat
    subprocesses instead of one subprocess looping `n_runs` times.

    `bench_time_limit` is treated as a total budget shared across all
    repeats (matching the single-process case, where it already bounds the
    whole `n_runs` loop) rather than a per-repeat budget, so this doesn't
    let a case run up to `n_runs` times longer than its single-process
    equivalent.
    """
    deadline = time.monotonic() + bench_time_limit
    rows: list[dict] = []
    return_code = 0
    failed_case: dict | None = None
    for _ in range(n_runs):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        return_code, repeat_rows, failed_case = _run_runner_once(
            bench_case, 1, remaining, py_spy_output=None, cprofile_output=None
        )
        rows.extend(repeat_rows)
        if return_code != 0:
            break
    return return_code, rows, failed_case


def _run_runner_once(
    bench_case: Case,
    n_runs: int,
    bench_time_limit: float,
    py_spy_output: Path | None,
    cprofile_output: Path | None,
) -> tuple[int, list[dict], dict | None]:
    bench_case_dict = bench_case.json_dict()
    with tempfile.TemporaryDirectory(prefix="sklbench-run-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        output_jsonl = tmp_path / "result.jsonl"
        command = generate_runner_command(
            bench_case,
            tmp_path,
            n_runs,
            output_jsonl,
            py_spy_output,
            cprofile_output,
        )
        proc = sp.Popen(
            command,
            stdout=sp.PIPE,
            stderr=sp.PIPE,
            encoding="utf-8",
            env=runner_env(bench_case),
        )
        if bench_case.bench.cpu_affinity is not None:
            # Pin right after spawn, before the process's own CPU-bound work
            # starts - see `pin_process_affinity`.
            pin_process_affinity(proc.pid, bench_case.bench.cpu_affinity)
        try:
            stdout, stderr = proc.communicate(timeout=bench_time_limit)
            return_code = proc.returncode
            stdout = stdout.strip()
            stderr = stderr.strip()
        except sp.TimeoutExpired:
            _kill_process_tree(proc.pid)
            stdout, stderr = proc.communicate()
            return_code = -9
            stdout = stdout.strip()
            stderr = stderr.strip()
            timeout_message = f"Runner exceeded time limit ({bench_time_limit:.1f} seconds)."
            stderr = f"{stderr}\n{timeout_message}".strip()

        if py_spy_output is not None:
            stderr, filtered_py_spy_error = filter_py_spy_stderr(stderr)
            if return_code != 0 and filtered_py_spy_error and not stderr:
                return_code = 0

        rows = parse_runner_jsonl(output_jsonl)
        logs = {"stdout": stdout, "stderr": stderr}
        failed_case = None
        if return_code != 0:
            failed_case = {
                "case": bench_case_dict,
                "return_code": return_code,
                "command": command,
                "logs": logs,
            }
        for row in rows:
            row["logs"] = logs.copy()
        return return_code, rows, failed_case
