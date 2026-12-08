"""LightGBM train time with its speed tricks turned off one at a time, 1 thread."""
import sys, time
import lightgbm as lgb
from load import load

HP = {"stumps": (10, 4, 0.5), "wide": (80, 63, 0.1), "small_slow": (300, 7, 0.05), "longer": (500, 63, 0.05)}
VARIANTS = {
    "default": {},
    "col_wise": {"force_col_wise": True},
    "row_wise": {"force_row_wise": True},
    "no_bundle": {"enable_bundle": False},
    "no_sparse": {"is_enable_sparse": False},
    "no_bundle_no_sparse": {"enable_bundle": False, "is_enable_sparse": False},
    "plain": {"enable_bundle": False, "is_enable_sparse": False, "force_col_wise": True},
    "plain_nofilter": {"enable_bundle": False, "is_enable_sparse": False, "force_col_wise": True, "feature_pre_filter": False},
}
for spec in sys.argv[1:]:
    name, hp = spec.split(":")
    X, _, y, _, task = load(name)
    n_iter, leaves, lr = HP[hp]
    base = dict(num_leaves=leaves, learning_rate=lr, min_child_samples=20, reg_lambda=0.1,
                max_bin=255, verbosity=-1, num_threads=1)
    if task == "classification":
        k = len(set(y))
        base |= {"objective": "multiclass", "num_class": k} if k > 2 else {"objective": "binary"}
    else:
        base["objective"] = "regression"
    if spec == sys.argv[1] or True:
        ds = lgb.Dataset(X, y, params=base | {"verbosity": 1}, free_raw_data=False)
        ds.construct()
        print(f"  {name}: num_feature={ds.num_feature()}")
    for vname, v in VARIANTS.items():
        params = base | v
        t = time.perf_counter()
        ds = lgb.Dataset(X, y, params=params, free_raw_data=False).construct()
        t_ds = time.perf_counter() - t
        lgb.train(params, ds, num_boost_round=n_iter)
        t_all = time.perf_counter() - t
        print(f"{name:22s} {hp:10s} {vname:20s} total {t_all:6.2f}s dataset {t_ds:5.2f}s train {t_all - t_ds:6.2f}s", flush=True)
