"""HGB verbose phase times vs LightGBM (Dataset construct + train), 1 thread."""
import contextlib, io, re, sys, time
import lightgbm as lgb
from load import load
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

HP = {"stumps": (10, 4, 0.5), "wide": (80, 63, 0.1), "small_slow": (300, 7, 0.05), "longer": (500, 63, 0.05)}
for spec in sys.argv[1:]:
    name, hp = spec.split(":")
    X, _, y, _, task = load(name)
    n_iter, leaves, lr = HP[hp]
    Est = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    hgb = Est(max_iter=n_iter, max_leaf_nodes=leaves, learning_rate=lr, min_samples_leaf=20,
              l2_regularization=0.1, max_bins=255, early_stopping=False, verbose=1, random_state=0)
    buf = io.StringIO()
    t = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        hgb.fit(X, y)
    t_hgb = time.perf_counter() - t
    out = buf.getvalue()
    def grab(pat):
        m = re.search(pat, out)
        return float(m.group(1)) if m else float("nan")
    phases = {k: grab(p) for k, p in {
        "bin": r"Binning [\d.]+ GB of training data: ([\d.]+) s",
        "hist": r"Time spent computing histograms:\s+([\d.]+)s",
        "split": r"Time spent finding best splits:\s+([\d.]+)s",
        "apply": r"Time spent applying splits:\s+([\d.]+)s",
        "pred": r"Time spent predicting:\s+([\d.]+)s"}.items()}
    params = dict(num_leaves=leaves, learning_rate=lr, min_child_samples=20, reg_lambda=0.1,
                  max_bin=255, verbosity=-1, num_threads=1)
    if task == "classification":
        k = y.nunique() if hasattr(y, "nunique") else len(set(y))
        params |= {"objective": "multiclass", "num_class": k} if k > 2 else {"objective": "binary"}
    else:
        params["objective"] = "regression"
    t = time.perf_counter()
    ds = lgb.Dataset(X, y, params=params, free_raw_data=False).construct()
    t_ds = time.perf_counter() - t
    lgb.train(params, ds, num_boost_round=n_iter)
    t_lgb = time.perf_counter() - t
    other = t_hgb - sum(phases.values())
    print(f"{name:22s} {hp:10s} HGB {t_hgb:7.2f}s [bin {phases['bin']:.2f} hist {phases['hist']:.2f} "
          f"split {phases['split']:.2f} apply {phases['apply']:.2f} pred {phases['pred']:.2f} other {other:.2f}]"
          f"  LGB {t_lgb:7.2f}s [dataset {t_ds:.2f} train {t_lgb - t_ds:.2f}]  ratio {t_hgb / t_lgb:.2f}", flush=True)
