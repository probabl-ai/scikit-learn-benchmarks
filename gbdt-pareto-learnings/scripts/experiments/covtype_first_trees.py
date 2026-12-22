"""First trees of HGB and LightGBM on covtype (benchmark repeat 1)."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

X_train, X_test, y_train, y_test = raw_split("covtype", 1)
X_train, X_test = PREPROCESSINGS["hgb_target"](X_train, X_test, y_train)
print("class frequencies:", {c: round(float(f), 4) for c, f in zip(*np.unique(y_train, return_counts=True)[0:1], np.unique(y_train, return_counts=True)[1] / len(y_train))})

hgb = HistGradientBoostingClassifier(
    max_iter=5, max_leaf_nodes=63, learning_rate=0.05, min_samples_leaf=20, l2_regularization=0.0,
    max_bins=255, early_stopping=False, random_state=1).fit(X_train, y_train)
print("HGB baseline raw prediction:", np.round(hgb._baseline_prediction.ravel(), 3))
for i, preds in enumerate(hgb._predictors):
    print(f"HGB tree {i}: max |leaf| per class " + " ".join(
        f"{max(abs(n['value']) for n in p.nodes if n['is_leaf']):7.3f}" for p in preds))

lgbm = LGBMClassifier(n_estimators=5, num_leaves=63, learning_rate=0.05, min_child_samples=20,
                      reg_lambda=0.0, max_bin=255, verbosity=-1, random_state=1).fit(X_train, y_train)
df = lgbm.booster_.trees_to_dataframe()
leaves = df[df["left_child"].isna()]
init = lgbm.booster_.dump_model().get("average_output")
for it in range(5):
    per_class = [leaves[leaves["tree_index"] == it * 7 + k]["value"].abs().max() for k in range(7)]
    print(f"LGBM tree {it}: max |leaf| per class " + " ".join(f"{v:7.3f}" for v in per_class))
print("LGBM first tree leaves include the init score?",
      "see min/max of class-0 tree 0 leaf values:",
      round(leaves[leaves["tree_index"] == 0]["value"].min(), 3), round(leaves[leaves["tree_index"] == 0]["value"].max(), 3))
