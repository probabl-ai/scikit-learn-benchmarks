"""HGB column-wise vs row-wise histograms (prototype), interleaved, 1 thread."""
import contextlib, io, os, re, statistics as st, sys, time
import numpy as np
from load import load
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

HP = {"stumps": (10, 4, 0.5), "fast": (30, 15, 0.2), "wide": (80, 63, 0.1), "small_slow": (300, 7, 0.05), "longer": (500, 63, 0.05)}
REPEATS = int(os.environ.get("REPEATS", "3"))
VARIANTS = os.environ.get("VARIANTS", "col,row").split(",")
for spec in sys.argv[1:]:
    name, hp = spec.split(":")
    X, X_test, y, _, task = load(name)
    n_iter, leaves, lr = HP[hp]
    Est = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    times = {v: [] for v in VARIANTS}
    hist = {v: [] for v in VARIANTS}
    preds = {}
    for r in range(REPEATS):
        for v in VARIANTS:
            os.environ["SKLEARN_HGB_ROWWISE"] = {"row": "1", "sparse": "sparse"}.get(v.removesuffix("+ub"), "0")
            os.environ["SKLEARN_HGB_USED_BINS"] = "1" if v.endswith("+ub") else "0"
            est = Est(max_iter=n_iter, max_leaf_nodes=leaves, learning_rate=lr, min_samples_leaf=20,
                      l2_regularization=0.1, max_bins=255, early_stopping=False, verbose=1, random_state=0)
            buf = io.StringIO()
            t = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                est.fit(X, y)
            times[v].append(time.perf_counter() - t)
            hist[v].append(float(re.search(r"Time spent computing histograms:\s+([\d.]+)s", buf.getvalue()).group(1)))
            preds[v] = est.predict(X_test) if task == "regression" else est.predict_proba(X_test)
    same = " ".join(f"{v}:{np.abs(preds[VARIANTS[0]] - preds[v]).max():.1e}" for v in VARIANTS[1:])
    med = {v: st.median(times[v]) for v in VARIANTS}
    print(f"{name:22s} {hp:10s} " + "  ".join(f"{v} {med[v]:6.2f}s (hist {st.median(hist[v]):6.2f}s)" for v in VARIANTS)
          + "  " + " ".join(f"col/{v} {med['col'] / med[v]:.2f}" for v in VARIANTS[1:]) + f"  maxdiff {same}", flush=True)
