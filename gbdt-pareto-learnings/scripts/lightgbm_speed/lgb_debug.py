import sys
import lightgbm as lgb
from load import load
for name in sys.argv[1:]:
    X, _, y, _, task = load(name)
    p = dict(num_leaves=63, min_child_samples=20, max_bin=255, verbosity=2, num_threads=1)
    if task == "classification":
        k = len(set(y)); p |= {"objective": "multiclass", "num_class": k} if k > 2 else {"objective": "binary"}
    else:
        p["objective"] = "regression"
    print("=====", name, flush=True)
    lgb.train(p, lgb.Dataset(X, y, params=p), num_boost_round=1)
