# ===============================================================================
# Copyright 2024 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===============================================================================

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder


class HGBCategoricalCapper(BaseEstimator, TransformerMixin):
    """Ordinal-encodes `category`-dtype columns down to <=252 categories
    (rare/excess values folded together via `min_frequency`/
    `max_categories`), then restores `category` dtype - so
    HistGradientBoosting's native per-column cardinality limit (255) is
    never hit, while it still gets to use its native categorical
    splitting/missing-value handling on those columns.

    The generated scripts (see `sklbench/codegen`) import it: fitted once on
    the train set of a single fit, or as a pipeline step of a search, fitted
    again on each split.
    """

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.categorical_columns_ = list(X.select_dtypes(["category"]).columns)
        if not self.categorical_columns_:
            return self
        self._encoder = ColumnTransformer(
            transformers=[
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=np.nan,
                        encoded_missing_value=-1,
                        min_frequency=5,
                        max_categories=252,
                    ),
                    self.categorical_columns_,
                )
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        self._encoder.set_output(transform="pandas")
        self._encoder.fit(X, y)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not self.categorical_columns_:
            return X
        X = self._encoder.transform(X)
        for column in self.categorical_columns_:
            X[column] = X[column].astype("category")
        return X
