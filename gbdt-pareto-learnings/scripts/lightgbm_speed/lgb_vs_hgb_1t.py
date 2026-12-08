import glob, json, statistics as st
HPS = ["stumps", "fast", "medium", "wide", "small_slow", "long", "long_wide", "longer"]
DS = ["bank_marketing", "amazon_employee_access", "kick", "kddcup09_churn", "covtype", "ames_housing", "california_housing", "medical_charges_nominal", "year_prediction_msd"]
rows = {}
for f in glob.glob("results/records/*.json"):
    try: r = json.load(open(f))
    except Exception: continue
    c = r["case"]
    if not c.get("metadata", {}).get("source_config", "").startswith("configs/gbdt_pareto_single") or not r.get("results"): continue
    lib = c["implementation"]["library"]
    if lib == "sklearn": lib = "pr" if r["software_hash"] == "721e3b" else "rel"
    rows[(lib, c["data"]["dataset"], c["metadata"]["hp_setting"])] = st.median(x["time_ms"]["fit"] for x in r["results"]) / 1000
print("PR HGB fit (s) / LightGBM fit (s) [ratio], 1 thread GNR")
print(f"{'':24s}" + "".join(f"{hp:>19s}" for hp in HPS))
for ds in DS:
    print(f"{ds:24s}" + "".join(f"{rows[('pr',ds,hp)]:7.2f}/{rows[('lightgbm',ds,hp)]:6.2f} {rows[('pr',ds,hp)]/rows[('lightgbm',ds,hp)]:4.1f}" for hp in HPS))
