"""HistGradientBoostingClassifier with its multiclass hessians scaled by a
factor of the number of classes K (LightGBM uses K / (K - 1))."""
from sklearn._loss.loss import HalfMultinomialLoss
from sklearn.ensemble import HistGradientBoostingClassifier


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


def lightgbm_factor(k):
    return k / (k - 1)


def max_abs_leaf(model):
    return max(abs(n["value"]) for preds in model._predictors for p in preds for n in p.nodes if n["is_leaf"])
