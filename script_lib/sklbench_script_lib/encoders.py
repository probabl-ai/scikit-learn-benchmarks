"""Transformers of the generated scripts that scikit-learn does not have."""

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

# Since 1.9, TargetEncoder takes its folds as a splitter.
_TARGET_ENCODER_CV_SPLITTER = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 9)


def _target_encoder(target_type: str = "auto") -> TargetEncoder:
    if _TARGET_ENCODER_CV_SPLITTER:
        folds = {"cv": KFold(n_splits=5, shuffle=True, random_state=0)}
    else:
        folds = {"cv": 5, "shuffle": True, "random_state": 0}
    return TargetEncoder(target_type=target_type, **folds)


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
            return _target_encoder(self.target_type)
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


class CategoryCapper(TransformerMixin, BaseEstimator):
    """`category` columns of a dataframe as integer categories, at most
    `max_categories` per column: the rare ones are grouped. The columns stay
    categorical. `max_categories=None` and `min_frequency=None` keep every
    category.

    Missing values are the category -1, categories not seen in `fit` are NaN.
    """

    def __init__(self, max_categories=None, min_frequency=None):
        self.max_categories = max_categories
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.categorical_columns_ = list(X.select_dtypes("category").columns)
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=-1,
            min_frequency=self.min_frequency,
            max_categories=self.max_categories,
        )
        if self.categorical_columns_:
            self.encoder_.fit(X[self.categorical_columns_])
        return self

    def transform(self, X):
        if not self.categorical_columns_:
            return X
        X = X.copy()
        codes = self.encoder_.transform(X[self.categorical_columns_])
        for column, values in zip(self.categorical_columns_, codes.T):
            values = pd.Series(values, index=X.index).astype("category")
            # Integer labels: XGBoost rejects floating point categories.
            X[column] = values.cat.rename_categories(values.cat.categories.astype("int64"))
        return X


class CappedCategoriesWithTargetEncoding(TransformerMixin, BaseEstimator):
    """`category` columns capped at `max_categories` categories (see
    `CategoryCapper`), plus a target-encoded copy of each, on all its
    categories.

    The low cap keeps native categorical splits from overfitting
    high-cardinality columns, and the target-encoded copies keep the signal
    of their rare categories.
    """

    def __init__(self, max_categories=20, min_frequency=5, target_type="auto"):
        self.max_categories = max_categories
        self.min_frequency = min_frequency
        self.target_type = target_type

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        self.capper_ = CategoryCapper(self.max_categories, self.min_frequency).fit(X)
        if not self.capper_.categorical_columns_:
            return self.capper_.transform(X)
        self.target_encoder_ = _target_encoder(self.target_type)
        # Cross-fitted: a training row is never encoded with its own target,
        # unlike a separate `fit` then `transform`.
        encoded = self.target_encoder_.fit_transform(self._categories(X), y)
        return self._with_encoded(X, encoded)

    def transform(self, X):
        if not self.capper_.categorical_columns_:
            return self.capper_.transform(X)
        return self._with_encoded(X, self.target_encoder_.transform(self._categories(X)))

    def _categories(self, X):
        # Strings, with missing values as their own category.
        X = X[self.capper_.categorical_columns_].astype("object")
        return X.where(X.notna(), "__missing__").astype(str)

    def _with_encoded(self, X, encoded):
        names = [f"{name}_target" for name in self.target_encoder_.get_feature_names_out()]
        encoded = pd.DataFrame(encoded, columns=names, index=X.index)
        return pd.concat([self.capper_.transform(X), encoded], axis=1)
