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

import logging
import warnings
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)


@lru_cache
def _torch_max_precision_float_dtype(device: str | None):
    """Highest-precision float dtype `device` actually supports.

    Some devices (e.g. Apple's MPS) don't support float64 at all - this
    mirrors what sklearn's own array API dispatch uses to pick a dtype,
    generic across devices rather than hardcoding a MPS special case.
    Cached per device: probing it (see array_api_compat's `dtypes()`)
    creates throwaway tensors, and this is called on every preprocessing
    repeat.
    """
    from sklearn.externals.array_api_compat import torch as xp_torch
    from sklearn.utils._array_api import _max_precision_float_dtype

    return _max_precision_float_dtype(xp_torch, device)


def _torch_dtype(dtype: str | None):
    if dtype is None:
        return None

    import torch

    dtype_aliases = {
        "float": "float32",
        "double": "float64",
        "int": "int64",
        "long": "int64",
    }
    dtype_name = dtype_aliases.get(dtype, dtype)
    torch_dtype = getattr(torch, dtype_name, None)
    if torch_dtype is None:
        raise ValueError(f"Unknown torch dtype {dtype}")
    return torch_dtype


def measure_dtype(data) -> str | None:
    """The array's actual dtype, e.g. "float32". A pandas DataFrame is
    "df(<dtypes>)", listing its distinct column dtypes."""
    if isinstance(data, pd.DataFrame):
        return f"df({'/'.join(sorted({str(dtype) for dtype in data.dtypes}))})"
    dtype = getattr(data, "dtype", None)
    return str(dtype).removeprefix("torch.") if dtype is not None else None


def convert_data(
    data,
    dformat: str | None = None,
    order: str | None = None,
    dtype: str | None = None,
    device: str = None,
    on_dtype_fallback: Callable[[str], None] | None = None,
):
    """Convert `data` to the requested library/order/dtype.

    A no-op unless `dformat`, `order` or `dtype` is given. `order` only applies to
    array libraries (numpy, dpnp, torch, ...): pandas (and, once introduced,
    polars) has no equivalent concept, so a DataFrame with an `order` and no
    `dformat` becomes a numpy array, and `dformat="pandas"` ignores `order`.

    `on_dtype_fallback` is called with the dtype that `device` couldn't hold
    (float64 on MPS) when `data` had to be downcast to the device's
    highest-precision float instead.
    """
    if dformat is None and order is None and dtype is None:
        return data
    if dtype == "preserve":
        dtype = None

    if sp.issparse(data):
        if dformat not in (None, "numpy") or order is not None:
            raise ValueError(
                f"Sparse data only supports a dtype, got dformat={dformat!r}, order={order!r}"
            )
        return data.astype(dtype) if dtype is not None else data

    keeps_pandas = dformat == "pandas" or (dformat is None and order is None)
    if isinstance(data, (pd.DataFrame, pd.Series)) and not keeps_pandas:
        data = data.to_numpy()

    if isinstance(data, (pd.DataFrame, pd.Series)):
        if dtype is not None:
            data = data.astype(dtype)
    else:
        if order == "F":
            data = np.asfortranarray(data, dtype=dtype)
        elif order == "C" or (order is None and dtype is not None):
            data = np.ascontiguousarray(data, dtype=dtype)
        elif order is not None:
            raise ValueError(f"Unknown data order {order}")

    if dformat is None:
        return data
    if dformat == "numpy":
        return data
    elif dformat == "pandas":
        if data.ndim == 1:
            return pd.Series(data)
        return pd.DataFrame(data)
    elif dformat == "dpnp":
        import dpnp

        return dpnp.array(data, dtype=dtype, order=order, device=device)
    elif dformat == "torch":
        import torch

        kwargs = {"device": device} if device is not None else {}
        torch_dtype = _torch_dtype(dtype)
        if torch_dtype is None and getattr(data, "dtype", None) == np.float64:
            # dtype="preserve"/None: torch would otherwise infer float64 from
            # `data`'s own dtype - resolve it explicitly so the device-support
            # check below still applies.
            torch_dtype = torch.float64
        if torch_dtype == torch.float64:
            torch_dtype = _torch_max_precision_float_dtype(device)
            if torch_dtype != torch.float64 and on_dtype_fallback is not None:
                on_dtype_fallback("float64")
        if torch_dtype is not None:
            kwargs["dtype"] = torch_dtype
        return torch.asarray(data, **kwargs)
    elif dformat == "dpctl":
        warnings.warn(
            "dpctl tensors are deprecated and support for them "
            "in scikit-learn_bench will be removed. "
            "Consider using dpnp arrays instead.",
            FutureWarning,
        )
        import dpctl.tensor

        return dpctl.tensor.asarray(data, dtype=dtype, order=order, device=device)
    elif dformat == "cudf":
        import cudf

        if data.ndim == 1:
            return cudf.Series(data)
        if order == "C":
            logger.warning("cudf.DataFrame is not compatible with C data order")
        return cudf.DataFrame(data)
    elif dformat == "cupy":
        import cupy

        return cupy.array(data)
    else:
        raise ValueError(f"Unknown data format {dformat}")
