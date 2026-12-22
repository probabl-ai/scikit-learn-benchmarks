import glob, json, math, statistics as st
HPS = ["stumps", "fast", "medium", "wide", "small_slow", "long", "long_wide", "longer"]
CLF = ["bank_marketing", "amazon_employee_access", "kick", "kddcup09_churn", "covtype"]
REG = ["ames_housing", "california_housing", "medical_charges_nominal", "year_prediction_msd"]
rows = {}
for f in glob.glob("results/records/*.json"):
    try: r = json.load(open(f))
    except json.JSONDecodeError: continue
    c = r["case"]; src = c.get("metadata", {}).get("source_config", "")
    if not src.startswith("configs/gbdt_pareto") or not r.get("results") or r["hardware_hash"] not in ("534824", "7e7d2b"):
        continue
    if r["software_hash"] == "d1ae7c":
        continue  # HGB (PR), multithread only
    single = (c["bench"].get("env") or {}).get("OMP_NUM_THREADS") == "1"
    lib = c["implementation"]["library"]
    metric = "ROC AUC" if c["metadata"]["task"] == "classification" else "R2"
    rows[(single, c["data"]["dataset"], c["metadata"]["hp_setting"], lib)] = (
        st.median(x["time_ms"]["fit"] for x in r["results"]) / 1000,
        st.mean(x["metrics"]["predict"][metric] for x in r["results"]))
print("records single-thread:", sum(1 for k in rows if k[0]), " multithread (xeon):", sum(1 for k in rows if not k[0]))
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
def ratios(single, a, b, dss):
    return [gm([rows[(single, ds, hp, a)][0] / rows[(single, ds, hp, b)][0] for hp in HPS]) for ds in dss]
for single in (True, False):
    print(f"\n=== {'1 thread' if single else '172 threads'}: HGB fit / library fit (>1 = library faster)")
    for lib in ["lightgbm", "xgboost", "catboost"]:
        for task, dss in [("clf", CLF), ("reg", REG)]:
            r = ratios(single, "sklearn", lib, dss)
            print(f"   {lib:8s} {task}: " + "  ".join(f"{d[:10]}={x:.2f}" for d, x in zip(dss, r)))
print("\n=== speed-up from 172 threads over 1 thread (1-thread fit / 172-thread fit)")
for lib in ["sklearn", "lightgbm", "xgboost", "catboost"]:
    for task, dss in [("clf", CLF), ("reg", REG)]:
        out = [gm([rows[(True, ds, hp, lib)][0] / rows[(False, ds, hp, lib)][0] for hp in HPS]) for ds in dss]
        print(f"   {lib:8s} {task}: " + "  ".join(f"{d[:10]}={x:.1f}" for d, x in zip(dss, out)))
print("\n=== max |test score difference| between 1 thread and 172 threads")
for lib in ["sklearn", "lightgbm", "xgboost", "catboost"]:
    d = [abs(rows[(True, ds, hp, lib)][1] - rows[(False, ds, hp, lib)][1]) for ds in CLF + REG for hp in HPS]
    print(f"   {lib:8s} {max(d):.4f}")
print("\n=== longest single-thread fits (median of the repeats)")
for k, v in sorted(((k, v) for k, v in rows.items() if k[0]), key=lambda kv: -kv[1][0])[:6]:
    print(f"   {k[1]:24s} {k[2]:10s} {k[3]:9s} {v[0]:7.1f}s")
