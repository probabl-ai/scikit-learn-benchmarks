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

from functools import lru_cache

import pandas as pd


@lru_cache
def _torch_max_precision_float_dtype(device: str | None):
    """Highest-precision float dtype `device` actually supports.

    Some devices (e.g. Apple's MPS) don't support float64 at all - this
    mirrors what sklearn's own array API dispatch uses to pick a dtype,
    generic across devices rather than hardcoding a MPS special case.
    """
    from sklearn.externals.array_api_compat import torch as xp_torch
    from sklearn.utils._array_api import _max_precision_float_dtype

    return _max_precision_float_dtype(xp_torch, device)


def measure_dtype(data) -> str | None:
    """The array's actual dtype, e.g. "float32". A pandas DataFrame is
    "df(<dtypes>)", listing its distinct column dtypes."""
    if isinstance(data, pd.DataFrame):
        return f"df({'/'.join(sorted({str(dtype) for dtype in data.dtypes}))})"
    dtype = getattr(data, "dtype", None)
    return str(dtype).removeprefix("torch.") if dtype is not None else None
