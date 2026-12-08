import json, os
from sklbench.config import load_cases_from_script
os.environ["PIXI_ENVIRONMENT_NAME"] = "gbdt"
full = [c.json_dict() for c in load_cases_from_script("configs/gbdt_pareto_single_thread.py")]
print("total cases:", len(full))
seen = []
sizes = []
for i in range(96):
    os.environ["GBDT_PARETO_SHARD"] = f"{i}/96"
    shard = [c.json_dict() for c in load_cases_from_script("configs/gbdt_pareto_single_thread.py")]
    sizes.append(len(shard))
    seen += [json.dumps(c, sort_keys=True) for c in shard]
print("shards cover every case exactly once:", sorted(seen) == sorted(json.dumps(c, sort_keys=True) for c in full))
print("cases per shard: min", min(sizes), "max", max(sizes))
c = full[0]; print(c["bench"], c["algorithm"]["estimator_params"].get("n_jobs"), c["implementation"])
print({x["implementation"]["library"]: {k: v for k, v in x["algorithm"]["estimator_params"].items() if k in ("n_jobs", "thread_count")} for x in full})
