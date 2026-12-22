import glob, json, math, statistics as st
HPS = ["stumps", "fast", "medium", "wide", "small_slow", "long", "long_wide", "longer"]
CLF = ["bank_marketing", "amazon_employee_access", "kick", "kddcup09_churn", "covtype"]
REG = ["ames_housing", "california_housing", "medical_charges_nominal", "year_prediction_msd"]
rows, new = {}, {"fail": 0, "hw": set(), "n": 0}
for f in glob.glob("results/records/*.json"):
    try: r = json.load(open(f))
    except json.JSONDecodeError: continue
    c = r["case"]; src = c.get("metadata", {}).get("source_config", "")
    if not src.startswith("configs/gbdt_pareto") or r["hardware_hash"] not in ("534824", "7e7d2b"):
        continue
    if c["implementation"]["library"] != "sklearn": continue
    single = (c["bench"].get("env") or {}).get("OMP_NUM_THREADS") == "1"
    build = "pr" if r["software_hash"] in ("d1ae7c", "721e3b") else "rel"
    if r["software_hash"] == "721e3b":
        new["n"] += 1; new["hw"].add(r["hardware_hash"]); new["fail"] += not r.get("results")
    if not r.get("results"): continue
    metric = "ROC AUC" if c["metadata"]["task"] == "classification" else "R2"
    rows[(single, build, c["data"]["dataset"], c["metadata"]["hp_setting"])] = (
        st.median(x["time_ms"]["fit"] for x in r["results"]) / 1000,
        [x["metrics"]["predict"][metric] for x in r["results"]])
print("new PR records:", new)
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
for single in (True, False):
    print(f"\n=== {'1 thread' if single else '172 threads'}: released fit / PR fit (>1 = PR faster)")
    for ds in CLF + REG:
        r = [rows[(single, "rel", ds, hp)][0] / rows[(single, "pr", ds, hp)][0] for hp in HPS]
        print(f"   {ds:24s} gm={gm(r):.2f} min={min(r):.2f} max={max(r):.2f}")
d = max(abs(a - b) for ds in CLF + REG for hp in HPS
        for a, b in zip(rows[(True, "rel", ds, hp)][1], rows[(True, "pr", ds, hp)][1]))
print("\nmax |score diff| PR vs released, 1 thread, per repeat:", d)
print("\n=== 1 thread: PR HGB fit / LightGBM-free check skipped; PR 1-thread vs PR 172 threads")
for ds in CLF + REG:
    print(f"   {ds:24s} {gm([rows[(True,'pr',ds,hp)][0]/rows[(False,'pr',ds,hp)][0] for hp in HPS]):.1f}")
