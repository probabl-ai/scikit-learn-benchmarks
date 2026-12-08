"""Does scaling HGB's multiclass hessians like LightGBM (K/(K-1)) or XGBoost
(2) stop the covtype collapse?"""
import time

import numpy as np
from sklearn._loss.loss import HalfMultinomialLoss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from covtype import native_and_target
from max_categories import raw_split
from sklbench.runners.datasets.preprocessing import PREPROCESSINGS


class ScaledHessianMultinomialLoss(HalfMultinomialLoss):
    def __init__(self, factor, **kwargs):
        super().__init__(**kwargs)
        self.factor = factor

    def gradient_hessian(self, *args, **kwargs):
        gradient, hessian = super().gradient_hessian(*args, **kwargs)
        hessian *= self.factor(self.n_classes)
        return gradient, hessian


class ScaledHessianHGB(HistGradientBoostingClassifier):
    def __init__(self, hessian_factor=None, **kwargs):
        super().__init__(**kwargs)
        self.hessian_factor = hessian_factor

    def _get_loss(self, sample_weight):
        if self.hessian_factor is None or self.n_trees_per_iteration_ == 1:
            return super()._get_loss(sample_weight)
        return ScaledHessianMultinomialLoss(
            self.hessian_factor, sample_weight=sample_weight, n_classes=self.n_trees_per_iteration_)


FACTORS = {"p(1-p) (HGB today)": None, "K/(K-1) (LightGBM)": lambda k: k / (k - 1), "2 (XGBoost)": lambda k: 2.0}
SETTINGS = {"long_wide": dict(max_iter=200, learning_rate=0.05), "longer": dict(max_iter=500, learning_rate=0.05)}
PREPS = {
    "B cap 20 + target (new)": lambda a, b, y: PREPROCESSINGS["hgb_target"](a, b, y),
    "C cap 252 + target": native_and_target(252),
    "E target only": native_and_target(20, keep_native=False),
}
SEEDS = {"B cap 20 + target (new)": [0, 1, 2], "C cap 252 + target": [0, 1], "E target only": [0, 1]}

raw = {seed: raw_split("covtype", seed) for seed in [0, 1, 2]}
for prep_name, prep in PREPS.items():
    data = {s: (*prep(raw[s][0], raw[s][1], raw[s][2]), raw[s][2], raw[s][3]) for s in SEEDS[prep_name]}
    print(f"\n=== {prep_name}, test ROC AUC per seed (split seed = random_state)", flush=True)
    for f_name, factor in FACTORS.items():
        cells = []
        for setting in SETTINGS.values():
            t0, aucs = time.perf_counter(), []
            for s, (a, b, ytr, yte) in data.items():
                model = ScaledHessianHGB(
                    hessian_factor=factor, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.0,
                    max_bins=255, early_stopping=False, random_state=s, **setting).fit(a, ytr)
                aucs.append(roc_auc_score(yte, model.predict_proba(b), multi_class="ovr"))
            cells.append(" ".join(f"{x:.4f}" for x in aucs) + f" ({(time.perf_counter() - t0) / len(aucs):3.0f}s)")
        print(f"  {f_name:20s} long_wide: {cells[0]:34s} longer: {cells[1]}", flush=True)
