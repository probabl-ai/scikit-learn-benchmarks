import glob, json, statistics as st
for f in glob.glob("results/records/*.json"):
    try: r = json.load(open(f))
    except Exception: continue
    c = r["case"]
    if c.get("metadata", {}).get("source_config") != "configs/hgb_scalability.py" or not r.get("results"): continue
    env = (c.get("bench") or {}).get("env") or {}
    if env.get("OMP_NUM_THREADS") not in ("1", "172", "16"): continue
    runs = [x for x in r["results"] if "binning_time" in (x.get("attributes") or {})]
    if not runs: continue
    fit = st.median(x["time_ms"]["fit"] for x in runs) / 1000
    a = {k: st.median(x["attributes"][k] for x in runs) for k in ("binning_time", "hist_time", "find_split_time", "apply_split_time")}
    d = c["data"]; p = c["algorithm"]["estimator_params"]
    print(f"{r['hardware_hash']} {r['software_hash']} t={env['OMP_NUM_THREADS']:>3s} {str(d.get('dataset') or d.get('generation_kwargs'))[:60]:60s} "
          f"leaves={p.get('max_leaf_nodes')} iter={p.get('max_iter')} fit={fit:7.2f}s hist={a['hist_time']/fit:4.0%} split={a['find_split_time']/fit:4.0%} apply={a['apply_split_time']/fit:4.0%} bin={a['binning_time']/fit:4.0%}")
