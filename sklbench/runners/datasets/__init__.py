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

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ...config import Data
from .loaders import dataset_loading_functions, load_openml_data
from .loading import (
    has_data_description,
    is_cached_as_sparse,
    load_data_description,
    load_from_cache_or_compute,
)


def load_raw_data(data_params: Data) -> tuple[dict, dict]:
    """Fetches the real dataset of a case, from the cache when it is there.
    Returns `(raw_data, data_description)`.
    """
    data_name = data_params.name(shortened=False)
    data_cache = os.environ.get("SKLBENCH_DATA_CACHE", "data_cache")
    raw_data_cache = os.path.join(data_cache, "raw")
    common_kwargs = {
        "data_name": data_name,
        "data_cache": data_cache,
        "raw_data_cache": raw_data_cache,
    }
    os.makedirs(data_cache, exist_ok=True)
    os.makedirs(raw_data_cache, exist_ok=True)

    if data_params.dataset is not None and data_params.dataset in dataset_loading_functions:
        raw_data, data_description = load_from_cache_or_compute(
            dataset_loading_functions[data_params.dataset], **common_kwargs
        )
    elif data_params.source == "fetch_openml":
        raw_data, data_description = load_from_cache_or_compute(
            load_openml_data, openml_id=data_params.id, **common_kwargs
        )
    else:
        raise ValueError(
            "Unable to get data from bench_case:\n"
            f"{data_params.model_dump(exclude_none=True)}"
        )
    if data_params.n_features is not None:
        raw_data = {**raw_data, "x": _first_features(raw_data["x"], data_params.n_features)}
    return raw_data, data_description


def dataset_facts(data_params: Data) -> dict:
    """What the script of a case needs to know about its real dataset before
    loading it (see `sklbench/codegen`). Loads the dataset if it is not in
    the cache yet."""
    data_name = data_params.name(shortened=False)
    data_cache = os.environ.get("SKLBENCH_DATA_CACHE", "data_cache")
    if not has_data_description(data_cache, data_name):
        load_raw_data(data_params)
    description = load_data_description(data_cache, data_name)
    keys = ("default_split", "n_classes", "preprocessing_defaults")
    facts = {key: description[key] for key in keys if key in description}
    if is_cached_as_sparse(data_cache, data_name, "x"):
        facts["sparse"] = True
    if description.get("categorical_columns", {}).get("x"):
        facts["categorical"] = True
    return facts


def _first_features(x, n_features: int):
    if n_features > x.shape[1]:
        raise ValueError(
            f"n_features={n_features} but the dataset only has {x.shape[1]} features"
        )
    if isinstance(x, pd.DataFrame):
        return x.iloc[:, :n_features].copy()
    if sp.issparse(x):
        return x[:, :n_features].tocsr()
    # A fresh copy in the original layout, so the sliced dataset looks like
    # a natively narrower one rather than a strided view of the full array.
    return np.array(x[:, :n_features], order="F" if measure_order(x) == "F" else "C")


def measure_order(data) -> str | None:
    """The array's actual memory layout ("C"/"F"), for libraries that expose
    numpy-style contiguity flags. None for other formats with no equivalent
    concept.

    A scipy sparse matrix or array is its format, e.g. "csr".

    A pandas DataFrame is "df(<layout>)", where <layout> is what `to_numpy()`
    would return - i.e. what an estimator handed the frame directly gets from
    `check_array`. Worked out from the blocks rather than by calling
    `to_numpy()`, which copies mixed-dtype frames and this runs inside the
    timed preprocessing step: a single ndarray block is stored transposed, as
    `(n_columns, n_rows)`, and a multi-block frame is always interleaved into
    a fresh F array.
    """
    if sp.issparse(data):
        return data.format
    if isinstance(data, pd.DataFrame):
        blocks = data._mgr.blocks
        if len(blocks) == 1 and isinstance(blocks[0].values, np.ndarray):
            layout = measure_order(blocks[0].values.T)
        else:
            layout = "F"
        return f"df({layout})" if layout is not None else "df"
    flags = getattr(data, "flags", None)
    if flags is None:
        return None
    try:
        if flags["C_CONTIGUOUS"]:
            return "C"
        if flags["F_CONTIGUOUS"]:
            return "F"
    except (KeyError, TypeError):
        return None
    return None


def measure_dtype(data) -> str | None:
    """The array's actual dtype, e.g. "float32". A pandas DataFrame is
    "df(<dtypes>)", listing its distinct column dtypes."""
    if isinstance(data, pd.DataFrame):
        return f"df({'/'.join(sorted({str(dtype) for dtype in data.dtypes}))})"
    dtype = getattr(data, "dtype", None)
    return str(dtype).removeprefix("torch.") if dtype is not None else None


def shape_desc(data) -> dict:
    desc = {"samples": data.shape[0]}
    if len(data.shape) == 2:
        desc["features"] = data.shape[1]
    if isinstance(data, pd.DataFrame):
        n_categorical = int((data.dtypes == "category").sum())
        if n_categorical:
            desc["n_categorical_features"] = n_categorical
    return desc
