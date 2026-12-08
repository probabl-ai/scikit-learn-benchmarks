import glob, json, math, statistics as st
from collections import defaultdict

HPS = ["stumps", "fast", "medium", "wide", "small_slow", "long", "long_wide", "longer"]
CLF = ["bank_marketing", "amazon_employee_access", "kick", "kddcup09_churn", "covtype"]
REG = ["ames_housing", "california_housing", "medical_charges_nominal", "year_prediction_msd"]
PR = {"3a7d42", "d1ae7c"}
rows = {}
for f in glob.glob("results/records/*.json"):
    try:
        r = json.load(open(f))
    except json.JSONDecodeError:
        continue
    c = r["case"]
    src = c.get("metadata", {}).get("source_config", "")
    if not src.startswith("configs/gbdt_pareto") or not r.get("results"):
        continue
    hw = {"37bc7b": "laptop", "534824": "xeon"}[r["hardware_hash"]]
    aw = "GOMP_SPINCOUNT" in (c["bench"].get("env") or {}) or hw == "xeon"
    lib = "pr" if r["software_hash"] in PR else c["implementation"]["library"]
    metric = "ROC AUC" if c["metadata"]["task"] == "classification" else "R2"
    fit = st.median(x["time_ms"]["fit"] for x in r["results"]) / 1000
    score = st.mean(x["metrics"]["predict"][metric] for x in r["results"])
    rows[(hw, aw, c["data"]["dataset"], c["metadata"]["hp_setting"], lib)] = (fit, score)

gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
TABS = [("laptop", False), ("laptop", True), ("xeon", True)]


def ratio_line(tab, a, b, datasets):
    hw, aw = tab
    out = []
    for ds in datasets:
        v = [rows[(hw, aw if a != "catboost" else (aw if hw == "xeon" else False), ds, hp, a)][0]
             / rows[(hw, aw if b != "catboost" else (aw if hw == "xeon" else False), ds, hp, b)][0]
             for hp in HPS
             if (hw, aw if a != "catboost" else (aw if hw == "xeon" else False), ds, hp, a) in rows
             and (hw, aw if b != "catboost" else (aw if hw == "xeon" else False), ds, hp, b) in rows]
        if v:
            out.append(gm(v))
    return f"{min(out):.2f}x to {max(out):.2f}x (per-dataset geomeans: " + ", ".join(f"{x:.2f}" for x in out) + ")"


for tab in TABS:
    print(f"\n######## {tab[0]}, {'active wait' if tab[1] else 'no active wait'}")
    for task, dss in [("classification", CLF), ("regression", REG)]:
        print(f"  -- {task}: fit time of X / fit time of Y (>1 means Y faster)")
        for a, b in [("sklearn", "lightgbm"), ("sklearn", "xgboost"), ("sklearn", "catboost"), ("sklearn", "pr"), ("lightgbm", "pr"), ("xgboost", "pr"), ("catboost", "pr")]:
            print(f"     {a:>8s} / {b:<8s} {ratio_line(tab, a, b, dss)}")
    print("  -- best test score per library")
    for ds in CLF + REG:
        best = {}
        for lib in ["sklearn", "pr", "xgboost", "lightgbm", "catboost"]:
            aw = tab[1] if (lib != "catboost" or tab[0] == "xeon") else False
            v = [rows[(tab[0], aw, ds, hp, lib)][1] for hp in HPS if (tab[0], aw, ds, hp, lib) in rows]
            if v:
                best[lib] = max(v)
        print(f"     {ds:24s} " + "  ".join(f"{k}={v:.4f}" for k, v in best.items()))

print("\n######## laptop: speed-up from active wait (no-aw fit / aw fit)")
for lib in ["sklearn", "pr", "xgboost", "lightgbm"]:
    for task, dss in [("clf", CLF), ("reg", REG)]:
        out = []
        for ds in dss:
            v = [rows[("laptop", False, ds, hp, lib)][0] / rows[("laptop", True, ds, hp, lib)][0] for hp in HPS]
            out.append(gm(v))
        print(f"   {lib:8s} {task}: {min(out):.2f}x to {max(out):.2f}x  ({', '.join(f'{x:.2f}' for x in out)})")
