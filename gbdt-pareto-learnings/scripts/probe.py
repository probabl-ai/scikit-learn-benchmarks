import json, sys, time
from pathlib import Path
from sklbench.config import load_cases_from_script, EstimatorCase
from sklbench.runners.estimator.__main__ import run_case_to_jsonl

datasets = sys.argv[1].split(",")
hps = sys.argv[2].split(",")
out = Path(sys.argv[3])
cases = [c for c in load_cases_from_script("configs/gbdt_pareto.py")]
print(len(cases), "cases")
for c in cases:
    c = EstimatorCase.model_validate(c) if isinstance(c, dict) else c
    if c.data.dataset not in datasets or c.metadata["hp_setting"] not in hps:
        continue
    t0 = time.perf_counter()
    try:
        run_case_to_jsonl(c, 1, out)
        row = json.loads(out.read_text().splitlines()[0])
        print(f"{c.data.dataset:24s} {c.metadata['hp_setting']:8s} {c.implementation.library:9s} fit={row['time_ms']['fit']/1000:7.2f}s pred={row['time_ms']['predict']/1000:6.2f}s auc={row['metrics']['predict']['ROC AUC']:.4f} train_auc={row['metrics']['fit']['ROC AUC']:.4f} thr={row['attributes'].get('n_threads')} wall={time.perf_counter()-t0:.1f}", flush=True)
    except Exception as e:
        print(c.data.dataset, c.metadata["hp_setting"], c.implementation.library, "FAILED", repr(e)[:500], flush=True)
