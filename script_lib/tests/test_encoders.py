import numpy as np
import pandas as pd
import pytest

from sklbench_script_lib.encoders import CappedCategoriesWithTargetEncoding, CategoryCapper


@pytest.fixture
def data():
    """100 categories, 10 of them frequent, with missing values, and an
    integer regression target that depends on the category."""
    rng = np.random.default_rng(0)
    codes = np.where(rng.random(2000) < 0.7, rng.integers(0, 10, 2000), rng.integers(0, 100, 2000))
    labels = pd.Series([f"category {code}" for code in codes])
    labels[rng.random(2000) < 0.05] = np.nan
    X = pd.DataFrame({"number": rng.random(2000), "category": labels.astype("category")})
    return X, 1000 * codes + rng.integers(0, 100, 2000)


def test_the_capper_keeps_every_category_by_default(data):
    X, _ = data
    encoded = CategoryCapper().fit_transform(X)["category"]

    # One to one with the original categories, missing values included.
    pairs = pd.DataFrame({"raw": X["category"].astype(object).fillna("missing"), "encoded": encoded})
    assert len(pairs.drop_duplicates()) == pairs["raw"].nunique() == encoded.nunique()
    # XGBoost rejects floating point categories.
    assert encoded.cat.categories.dtype == "int64"


def test_categories_not_seen_in_fit_are_missing(data):
    X, _ = data
    capper = CategoryCapper().fit(X[X["category"] != "category 1"])
    encoded = capper.transform(X)["category"]
    assert encoded[X["category"] == "category 1"].isna().all()
    assert encoded[X["category"] != "category 1"].notna().all()


def test_capped_categories_come_with_a_target_encoding_of_all_of_them(data):
    X, y = data
    encoder = CappedCategoriesWithTargetEncoding(max_categories=20, target_type="continuous")
    X_train = encoder.fit_transform(X, y)
    X_test = encoder.transform(X)

    for encoded in (X_train, X_test):
        assert isinstance(encoded["category"].dtype, pd.CategoricalDtype)
        # 20 categories, plus one for the missing values.
        assert encoded["category"].nunique() <= 21
        # The rare categories that the cap groups keep different encodings.
        assert encoded["category_target"].nunique() >= 90
        assert encoded["category_target"].notna().all()
        pd.testing.assert_series_equal(encoded["number"], X["number"])
    # Cross-fitted: training rows aren't encoded with their own target.
    assert not np.allclose(X_train["category_target"], X_test["category_target"])


def test_numeric_data_is_left_as_is(data):
    X, y = data
    X = X[["number"]]
    for encoder in (CategoryCapper(), CappedCategoriesWithTargetEncoding()):
        pd.testing.assert_frame_equal(encoder.fit_transform(X, y), X)
        pd.testing.assert_frame_equal(encoder.transform(X), X)
