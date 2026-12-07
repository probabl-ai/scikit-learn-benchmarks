import numpy as np
import pandas as pd

from sklbench.runners.datasets.preprocessing import HGBCategoricalCapper


def test_the_capper_keeps_the_columns_and_their_categorical_dtype():
    rng = np.random.default_rng(0)
    n_samples = 300
    x = pd.DataFrame({
        "zone": pd.Categorical(rng.choice(["a", "b", "c", None], n_samples)),
        "street": pd.Categorical(rng.choice(["north", "south", "east"], n_samples)),
        "area": rng.normal(100, 30, n_samples),
    })

    capped = HGBCategoricalCapper().fit_transform(x)

    assert set(capped.columns) == set(x.columns)
    for column in ("zone", "street"):
        assert isinstance(capped[column].dtype, pd.CategoricalDtype)


def test_the_capper_keeps_at_most_252_categories():
    x = pd.DataFrame({"id": pd.Categorical(np.arange(3000) % 600)})

    capped = HGBCategoricalCapper().fit_transform(x)

    assert capped["id"].nunique() <= 252
