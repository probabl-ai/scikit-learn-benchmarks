"""Transformers of the generated scripts that scikit-learn does not have."""

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

# Since 1.9, TargetEncoder takes its folds as a splitter.
_TARGET_ENCODER_CV_SPLITTER = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 9)


class CategoricalEncoder(TransformerMixin, BaseEstimator):
    """Encoder of categorical columns with the kind of encoding as a
    parameter, so that a hyperparameter search can tune it.

    `encoding` is "ordinal", "one-hot" or "target". `max_categories` and
    `min_frequency` don't apply to "target".
    """

    def __init__(
        self,
        encoding="ordinal",
        min_frequency=5,
        max_categories=None,
        unknown_value=np.nan,
        target_type="auto",
    ):
        self.encoding = encoding
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.unknown_value = unknown_value
        self.target_type = target_type

    def _build_encoder(self):
        if self.encoding == "ordinal":
            return OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=self.unknown_value,
                encoded_missing_value=-1,
                min_frequency=self.min_frequency,
                max_categories=self.max_categories,
            )
        if self.encoding == "one-hot":
            return OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                max_categories=self.max_categories,
                min_frequency=self.min_frequency,
                # Forests don't support missing values in sparse input.
                sparse_output=False,
            )
        if self.encoding == "target":
            if _TARGET_ENCODER_CV_SPLITTER:
                folds = {"cv": KFold(n_splits=5, shuffle=True, random_state=0)}
            else:
                folds = {"cv": 5, "shuffle": True, "random_state": 0}
            return TargetEncoder(target_type=self.target_type, **folds)
        raise ValueError(f"Unknown encoding {self.encoding!r}")

    def fit(self, X, y=None):
        self.encoder_ = self._build_encoder().fit(X, y)
        return self

    def fit_transform(self, X, y=None):
        # Not `fit(X, y).transform(X)`: TargetEncoder cross-fits in `fit_transform`.
        self.encoder_ = self._build_encoder()
        return self.encoder_.fit_transform(X, y)

    def transform(self, X):
        return self.encoder_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.encoder_.get_feature_names_out(input_features)
