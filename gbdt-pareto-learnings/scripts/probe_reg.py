import json, os, sys, time
from pathlib import Path
from sklbench.config import load_cases_from_script
from sklbench.runners.estimator.__main__ import run_case_to_jsonl

out = Path(sys.argv[1])
for case in load_cases_from_script("configs/gbdt_pareto.py"):
    if case.data.dataset not in ("ames_housing", "california_housing") or case.metadata["hp_setting"] not in ("stumps", "wide"):
        continue
    try:
        run_case_to_jsonl(case, 1, out)
        row = json.loads(out.read_text().splitlines()[0])
        m = row["metrics"]
        print(f"{case.data.dataset:20s} {case.metadata['hp_setting']:7s} {case.implementation.library:9s} fit={row['time_ms']['fit']/1000:6.2f}s test_R2={m['predict']['R2']:.4f} train_R2={m['fit']['R2']:.4f}", flush=True)
    except Exception as e:
        print(case.data.dataset, case.metadata["hp_setting"], case.implementation.library, "FAILED", repr(e)[:300], flush=True)
