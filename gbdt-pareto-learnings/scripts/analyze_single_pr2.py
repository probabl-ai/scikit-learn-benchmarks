import glob, json, math, statistics as st
HPS = ["stumps", "fast", "medium", "wide", "small_slow", "long", "long_wide", "longer"]
DS = ["bank_marketing", "amazon_employee_access", "kick", "kddcup09_churn", "covtype", "ames_housing", "california_housing", "medical_charges_nominal", "year_prediction_msd"]
rows = {}
for f in glob.glob("results/records/*.json"):
    try: r = json.load(open(f))
    except json.JSONDecodeError: continue
    c = r["case"]
    if not c.get("metadata", {}).get("source_config", "").startswith("configs/gbdt_pareto_single") or not r.get("results"): continue
    lib = c["implementation"]["library"]
    if lib == "sklearn": lib = "pr" if r["software_hash"] == "721e3b" else "rel"
    rows[(lib, c["data"]["dataset"], c["metadata"]["hp_setting"])] = st.median(x["time_ms"]["fit"] for x in r["results"])
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
for base in ("rel", "pr"):
    print(f"--- {base} HGB fit / lib fit, 1 thread")
    for lib in ("lightgbm", "xgboost", "catboost"):
        v = [gm([rows[(base, ds, hp)] / rows[(lib, ds, hp)] for hp in HPS]) for ds in DS]
        print(f"  {lib:9s} min={min(v):.2f} max={max(v):.2f}  " + " ".join(f"{x:.2f}" for x in v))
