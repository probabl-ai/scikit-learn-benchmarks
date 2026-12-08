"""HistGradientBoosting with LightGBM/XGBoost's `max_delta_step`: each leaf's
Newton step -G/H is clipped to [-max_delta_step, max_delta_step] before the
learning rate is applied."""
from contextlib import contextmanager

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting import gradient_boosting
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower


@contextmanager
def _capped_grower(max_delta_step):
    class CappedTreeGrower(TreeGrower):
        def _apply_shrinkage(self):
            for leaf in self.finalized_leaves:
                leaf.value = self.shrinkage * np.clip(leaf.value, -max_delta_step, max_delta_step)

    original = gradient_boosting.TreeGrower
    gradient_boosting.TreeGrower = CappedTreeGrower
    try:
        yield
    finally:
        gradient_boosting.TreeGrower = original


class CappedStepHGB(HistGradientBoostingClassifier):
    def __init__(self, max_delta_step=None, **kwargs):
        super().__init__(**kwargs)
        self.max_delta_step = max_delta_step

    def fit(self, X, y, **kwargs):
        if self.max_delta_step is None:
            return super().fit(X, y, **kwargs)
        with _capped_grower(self.max_delta_step):
            return super().fit(X, y, **kwargs)


def max_abs_leaf(model):
    return max(abs(n["value"]) for preds in model._predictors for p in preds for n in p.nodes if n["is_leaf"])
