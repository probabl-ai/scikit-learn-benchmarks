"""Dumps the first exploding HGB leaf on covtype (benchmark repeat 1)."""
import numpy as np
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS

X_train, X_test, y_train, y_test = raw_split("covtype", 1)
X_train, X_test = PREPROCESSINGS["hgb_target"](X_train, X_test, y_train)
LR = 0.05
est = HistGradientBoostingClassifier(
    max_iter=200, max_leaf_nodes=63, learning_rate=LR, min_samples_leaf=20, l2_regularization=0.0,
    max_bins=255, early_stopping=False, random_state=1).fit(X_train, y_train)

first = next(
    (i, k) for i, preds in enumerate(est._predictors) for k, p in enumerate(preds)
    if max(abs(n["value"]) for n in p.nodes if n["is_leaf"]) > 20
)
i, k = first
predictor = est._predictors[i][k]
leaf = max((n for n in predictor.nodes if n["is_leaf"]), key=lambda n: abs(n["value"]))
print(f"first leaf with |value| > 20: iteration {i}, class {est.classes_[k]}, value {leaf['value']:.2f}, "
      f"count {leaf['count']}, depth {leaf['depth']}")

# Raw predictions HGB used to compute the gradients of tree i.
if i == 0:
    raw = np.broadcast_to(est._baseline_prediction, (len(X_train), est.n_trees_per_iteration_))
else:
    for step, raw in enumerate(est._staged_raw_predict(X_train)):
        if step == i - 1:
            break
proba = softmax(raw, axis=1)
y_k = (np.asarray(y_train) == est.classes_[k]).astype(np.float64)
p_k = proba[:, k]
grad = (p_k - y_k).astype(np.float32)
hess = (p_k * (1 - p_k)).astype(np.float32)

Xp = est._preprocess_X(X_train, reset=False)
bitsets, f_idx_map = est._bin_mapper.make_known_categories_bitsets()
values = predictor.predict(Xp, bitsets, f_idx_map, 16)
in_leaf = values == leaf["value"]
G, H = grad[in_leaf].astype(np.float64).sum(), hess[in_leaf].astype(np.float64).sum()
print(f"samples in leaf: {in_leaf.sum()}, of class {est.classes_[k]}: {int(y_k[in_leaf].sum())}")
print(f"G = {G:.6g}, H = {H:.6g}, -G/H * lr = {-G / H * LR:.3f}")
print(f"hessians in leaf: min {hess[in_leaf].min():.3g}, median {np.median(hess[in_leaf]):.3g}, "
      f"max {hess[in_leaf].max():.3g}, exactly 0 in float32: {(hess[in_leaf] == 0).sum()}")
order = np.argsort(-np.abs(grad[in_leaf]))[:8]
print("largest |gradients| in leaf (y_k, p_k, grad, hess):")
for j in order:
    print(f"   y={y_k[in_leaf][j]:.0f} p={p_k[in_leaf][j]:.3g} grad={grad[in_leaf][j]:.4g} hess={hess[in_leaf][j]:.3g}")
print("raw predictions of class k in leaf: min %.2f max %.2f" % (raw[in_leaf, k].min(), raw[in_leaf, k].max()))
