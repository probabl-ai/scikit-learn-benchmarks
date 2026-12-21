"""What a benchmark repeat measures, and on which data. Timings are only comparable
if these hold, and a dashboard can't tell when they don't."""

import json
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest
import sklearn
import sklearn.datasets

from sklbench.codegen import render
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge

from sklbench.config import EstimatorCase, HPTuningCase
from sklbench.config.models.estimator import Data
from sklbench_script_lib.datasets import dataset_facts
from sklbench_script_lib.datasets.loaders import dataset_loading_functions


GENERATION = {"n_samples": 300, "n_features": 4}


def _case(implementation=None, generation_kwargs=GENERATION, **estimator_params):
    return EstimatorCase(
        algorithm={"estimator": "Ridge", "estimator_params": estimator_params},
        data={"source": "make_regression", "generation_kwargs": generation_kwargs},
        implementation=implementation or {"library": "sklearn"},
    )


def _run_script(monkeypatch, tmp_path, case, estimator_class, n_runs=1, **other_facts):
    """Runs the generated script of `case` in this process, with
    `estimator_class` in place of the benchmarked estimator."""
    module = types.ModuleType("fake_estimators")
    setattr(module, case.algorithm.estimator, estimator_class)
    monkeypatch.setitem(sys.modules, "fake_estimators", module)
    facts = {
        "estimator_module": "fake_estimators",
        "accepts_random_state": "random_state" in estimator_class.__init__.__code__.co_varnames,
        **other_facts,
    }
    output = tmp_path / "result.jsonl"
    monkeypatch.setattr(
        sys, "argv", ["script.py", "--n-runs", str(n_runs), "--output-jsonl", str(output)]
    )
    exec(compile(render(case, facts), "script.py", "exec"), {"__name__": "__main__"})
    return [json.loads(line) for line in output.read_text().splitlines()]


def _subsets(monkeypatch, tmp_path, case, repeat=0, **other_facts):
    """What the script of `case` hands to the estimator on `repeat`."""
    seen = []

    class Spy:
        def __init__(self, random_state=None):
            pass

        def fit(self, x, y):
            seen.append([x, None, y])
            return self

        def predict(self, x):
            if seen[-1][1] is None:
                seen[-1][1] = x
            return np.zeros(len(x))

    _run_script(monkeypatch, tmp_path, case, Spy, n_runs=repeat + 1, **other_facts)
    return seen[repeat]


def test_times_only_cover_what_they_are_named_after(monkeypatch, tmp_path):
    """With a clock that only moves inside each step, including the quality metrics
    that call `predict` again after it was timed."""
    clock = [0.0]

    class SlowEstimator:
        def __init__(self, random_state=None):
            pass

        def fit(self, x, y):
            clock[0] += 7
            return self

        def predict(self, x):
            clock[0] += 3
            return np.zeros(len(x))

    real_generate, real_convert = sklearn.datasets.make_regression, np.ascontiguousarray

    def slow_generate(*args, **kwargs):
        clock[0] += 11
        return real_generate(*args, **kwargs)

    def slow_convert(*args, **kwargs):
        clock[0] += 5
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(sklearn.datasets, "make_regression", slow_generate)
    monkeypatch.setattr(np, "ascontiguousarray", slow_convert)
    case = _case()
    case.data.dtype = "float32"

    (row,) = _run_script(monkeypatch, tmp_path, case, SlowEstimator)

    # One conversion per subset.
    assert row["time_ms"] == {"preprocessing": 4 * 5000, "fit": 7000, "predict": 3000}


def test_every_implementation_gets_the_same_data(monkeypatch, tmp_path):
    reference = _subsets(monkeypatch, tmp_path, _case(), repeat=1)
    sklearnex_case = _case({"library": "sklearnex", "device": "cpu"})
    sklearnex = _subsets(monkeypatch, tmp_path, sklearnex_case, repeat=1)

    for subset, other_subset in zip(reference, sklearnex):
        np.testing.assert_array_equal(subset, other_subset)


def test_repeats_differ_but_are_reproducible(monkeypatch, tmp_path):
    first = _subsets(monkeypatch, tmp_path, _case(), repeat=0)

    np.testing.assert_array_equal(first[0], _subsets(monkeypatch, tmp_path, _case(), repeat=0)[0])
    assert not np.array_equal(first[0], _subsets(monkeypatch, tmp_path, _case(), repeat=1)[0])


def test_each_repeat_gets_its_own_seed_unless_the_case_sets_one(monkeypatch, tmp_path):
    class Model:
        def __init__(self, random_state=None):
            self.seed_ = random_state

        def fit(self, x, y):
            self.n_train_ = len(x)
            self.first_value_ = float(x[0, 0])
            return self

        def predict(self, x):
            return np.zeros(len(x))

    def seeds(case):
        rows = _run_script(monkeypatch, tmp_path, case, Model, n_runs=3)
        # What the estimator and the data really got, then what the record says.
        got = [row["attributes"]["seed"] for row in rows]
        datasets = {row["attributes"]["first_value"] for row in rows}
        assert got == [row["random_state"]["estimator"] for row in rows]
        return got, [row["random_state"]["data"] for row in rows], len(datasets)

    assert seeds(_case()) == ([0, 1, 2], [0, 1, 2], 3)
    pinned = _case(generation_kwargs={**GENERATION, "random_state": 7}, random_state=5)
    assert seeds(pinned) == ([5, 5, 5], [7, 7, 7], 1)


def test_the_estimator_gets_the_dtype_and_order_of_the_case(monkeypatch, tmp_path):
    case = _case()
    case.data.dtype, case.data.order = "float32", "F"

    x_train, x_test, y_train = _subsets(monkeypatch, tmp_path, case)

    for subset in (x_train, x_test, y_train):
        assert subset.dtype == np.float32 and subset.flags.f_contiguous


def _register_dataset(monkeypatch, tmp_path, name, x, y, **description):
    loader = lambda raw_data_cache: ({"x": x, "y": y}, dict(description))
    monkeypatch.setitem(dataset_loading_functions, name, loader)
    monkeypatch.setenv("SKLBENCH_DATA_CACHE", str(tmp_path / "data_cache"))


@pytest.fixture
def mixed_dataset(monkeypatch, tmp_path):
    """A real dataset named "mixed", with categorical and numeric columns and
    missing values in both."""
    rng = np.random.default_rng(0)
    n_samples = 300
    area = rng.normal(100, 30, n_samples)
    area[rng.random(n_samples) < 0.1] = np.nan
    x = pd.DataFrame({
        "zone": pd.Categorical(rng.choice(["a", "b", "c", None], n_samples)),
        "area": area,
        "year": rng.integers(1900, 2020, n_samples).astype(float),
    })
    split = {"test_size": 0.25, "random_state": 3}
    _register_dataset(
        monkeypatch, tmp_path, "mixed", x, rng.normal(size=n_samples), default_split=split
    )


def _dataset_facts(data):
    return {
        "dataset": dataset_facts(dataset=data.dataset, source=data.source, id=data.id),
        "sklearn_version": [int(part) for part in sklearn.__version__.split(".")[:2]],
    }


def test_nystroem_features_keep_the_dtype_and_order_of_the_case(monkeypatch, tmp_path, mixed_dataset):
    """Nystroem returns a new array, whether it runs before or after the conversion."""
    case = _case()
    case.data = Data(
        dataset="mixed",
        preprocessing_kind="linear",
        preprocessing_kwargs={"nystroem": {"n_components": 20}},
        dtype="float32",
        order="F",
    )
    for sklearn_version in ([1, 8], [1, 9]):
        facts = _dataset_facts(case.data) | {"sklearn_version": sklearn_version}
        x_train, x_test, _ = _subsets(monkeypatch, tmp_path, case, **facts)
        for subset in (x_train, x_test):
            assert subset.shape[1] == 20
            assert subset.dtype == np.float32 and subset.flags.f_contiguous


class SearchSpy(BaseEstimator):
    """Records what each fit of a search gets."""

    fits = []

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        self.fits.append((self.alpha, x))
        self.is_fitted_ = True
        return self

    def predict(self, x):
        return np.zeros(len(x))


def _search_case(kind=None, preprocessing_kwargs=None, **hptuning):
    return HPTuningCase(
        algorithm={"estimator": "Ridge"},
        data=Data(
            dataset="mixed", preprocessing_kind=kind, preprocessing_kwargs=preprocessing_kwargs or {}
        ),
        hptuning={"candidates": [{"estimator__alpha": 0.1}, {"estimator__alpha": 10}], **hptuning},
    )


def _run_search(monkeypatch, tmp_path, case):
    monkeypatch.setattr(SearchSpy, "fits", [])
    (row,) = _run_script(monkeypatch, tmp_path, case, SearchSpy, **_dataset_facts(case.data))
    return row, SearchSpy.fits


def _encoded_features(monkeypatch, tmp_path, kind, preprocessing_kwargs, search):
    """The features an estimator is fitted on, in a search or in a single fit."""
    if search:
        _, fits = _run_search(monkeypatch, tmp_path, _search_case(kind, preprocessing_kwargs))
        return fits[0][1]
    case = _case()
    case.data = Data(
        dataset="mixed", preprocessing_kind=kind, preprocessing_kwargs=preprocessing_kwargs or {}
    )
    return _subsets(monkeypatch, tmp_path, case, **_dataset_facts(case.data))[0]


def test_standard_preprocessing_scales_with_the_training_set(monkeypatch, tmp_path):
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(300, 2)) * [1, 1000] + [5, 0], columns=["a", "b"])
    split = {"test_size": 0.25, "shuffle": False}
    _register_dataset(monkeypatch, tmp_path, "numbers", x, np.zeros(300), default_split=split)
    case = _case()
    case.data = Data(dataset="numbers", preprocessing_kind="standard", dtype="float32")
    x_train, x_test, _ = _subsets(monkeypatch, tmp_path, case, **_dataset_facts(case.data))

    raw_train, raw_test = x.to_numpy()[:225], x.to_numpy()[225:]
    assert x_train.dtype == x_test.dtype == np.float32
    np.testing.assert_allclose(x_train.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(x_train.std(axis=0), 1, rtol=1e-5)
    np.testing.assert_allclose(x_test, (raw_test - raw_train.mean(axis=0)) / raw_train.std(axis=0), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("search", [False, True])
def test_trees_and_linear_encoders_give_numbers(monkeypatch, tmp_path, mixed_dataset, search):
    trees = _encoded_features(monkeypatch, tmp_path, "trees", None, search)
    no_nans = _encoded_features(monkeypatch, tmp_path, "trees", {"remove_nans": True}, search)
    linear = _encoded_features(monkeypatch, tmp_path, "linear", None, search)

    assert trees.shape[1] == no_nans.shape[1] == 3
    assert np.isnan(trees).any() and not np.isnan(no_nans).any()
    # A missing category has its own code.
    assert (no_nans == -1).any()
    # One-hot and target encoded categories, splines of the numbers.
    assert linear.shape[1] > 3 and not np.isnan(linear).any()


def test_a_search_can_tune_the_encoding_of_the_trees(monkeypatch, tmp_path, mixed_dataset):
    encodings = ["ordinal", "one-hot", "target"]
    case = _search_case("trees", {"tunable_encoding": True})
    case.hptuning.candidates = [{"preprocessor__encoder__encoding": name} for name in encodings]

    _, fits = _run_search(monkeypatch, tmp_path, case)

    n_features = {encoding: x.shape[1] for (_, x), encoding in zip(fits[::3], encodings)}
    # One column per category with one-hot, one per feature otherwise.
    assert n_features["ordinal"] == n_features["target"] == 3 < n_features["one-hot"]


@pytest.mark.parametrize("search", [False, True])
def test_the_hgb_encoder_keeps_categories(monkeypatch, tmp_path, mixed_dataset, search):
    features = _encoded_features(monkeypatch, tmp_path, "hgb", None, search)

    assert list(features.columns) == ["zone", "area", "year"]
    assert isinstance(features["zone"].dtype, pd.CategoricalDtype)


def test_the_hgb_encoder_keeps_at_most_252_categories(monkeypatch, tmp_path):
    # Each id is frequent enough to be kept without the cap.
    x = pd.DataFrame({"id": pd.Categorical(np.arange(30000) % 600), "area": np.arange(30000.0)})
    _register_dataset(monkeypatch, tmp_path, "ids", x, np.arange(30000.0))
    case = _case()
    case.data = Data(dataset="ids", preprocessing_kind="hgb")
    facts = _dataset_facts(case.data)

    x_train, x_test, _ = _subsets(monkeypatch, tmp_path, case, **facts)
    assert x_train["id"].nunique() <= 252 and x_test["id"].nunique() <= 252

    # Nothing to encode in a dataset without categories.
    del facts["dataset"]["categorical"]
    estimator = {"estimator_module": "fake_estimators", "accepts_random_state": True}
    assert "OrdinalEncoder" not in render(case, estimator | facts)


def test_a_search_fits_each_candidate_on_each_split(monkeypatch, tmp_path, mixed_dataset):
    case = _search_case(n_splits=3, test_size=0.2, max_samples=200)

    row, fits = _run_search(monkeypatch, tmp_path, case)

    # The data description of the record fits the best candidate once more.
    search_fits = fits[:6]
    assert [alpha for alpha, _ in search_fits] == [0.1] * 3 + [10] * 3
    assert {len(x) for _, x in search_fits} == {160}
    tasks = [(task["candidate_index"], task["split_index"]) for task in row["cv_task_times"]]
    assert tasks == [(candidate, split) for candidate in range(2) for split in range(3)]
    assert row["data_desc"]["raw"] == {"n_samples": 200, "n_features": 3}
    assert row["scoring"] == "r2"


@pytest.mark.parametrize("threads_per_fit, n_jobs", [(3, 2), (16, 1)])
def test_a_search_with_threads_per_fit_shares_the_cpus_between_its_fits(
    monkeypatch, tmp_path, mixed_dataset, threads_per_fit, n_jobs
):
    case = _search_case("trees", {"remove_nans": True}, threads_per_fit=threads_per_fit)
    monkeypatch.setattr("joblib.cpu_count", lambda only_physical_cores=False: 6)

    # A class that the workers can import.
    (row,) = _run_script(monkeypatch, tmp_path, case, Ridge, **_dataset_facts(case.data))

    assert row["n_jobs"] == n_jobs
    assert len(row["cv_task_times"]) == 6


def test_the_folds_of_a_search_leave_each_row_out_once(monkeypatch, tmp_path, mixed_dataset):
    case = _search_case(cv="kfold", n_splits=4, max_samples=200)

    _, fits = _run_search(monkeypatch, tmp_path, case)

    train_sets = [x.index for _, x in fits[:4]]
    assert {len(rows) for rows in train_sets} == {150}
    assert set(np.concatenate(train_sets).tolist().count(row) for row in train_sets[0]) == {3}


@pytest.mark.parametrize("split_kwargs", [{}, {"test_size": 0.3}])
def test_train_and_test_partition_the_data(monkeypatch, tmp_path, split_kwargs):
    rows = np.arange(100)
    _register_dataset(monkeypatch, tmp_path, "rows", pd.DataFrame({"row": rows}), rows)
    case = _case()
    case.data = Data(dataset="rows", split_kwargs=split_kwargs)

    x_train, x_test, y_train = _subsets(monkeypatch, tmp_path, case, **_dataset_facts(case.data))

    train, test = set(x_train["row"]), set(x_test["row"])
    assert not train & test
    assert train | test == set(rows)
    assert len(test) == (30 if split_kwargs else 25)
    # Features and target stay aligned through the split.
    np.testing.assert_array_equal(x_train["row"], y_train)


def test_float64_data_falls_back_to_float32_on_a_device_without_float64(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    case = _case({"library": "sklearn", "data_library": "torch", "device": "cpu"})

    def fit_data(max_float):
        seen = []

        class Spy:
            def __init__(self, random_state=None):
                pass

            def fit(self, x, y):
                seen.append(x)
                return self

            def predict(self, x):
                return torch.zeros(len(x))

        monkeypatch.setattr("sklbench_script_lib.helpers.Recorder.quality_metrics", lambda *args: {})
        (row,) = _run_script(monkeypatch, tmp_path, case, Spy, torch_max_float=max_float)
        return seen[0].dtype, row["data_desc"]["fit"].get("dtype_fallback_from")

    assert fit_data("float32") == (torch.float32, "float64")
    assert fit_data("float64") == (torch.float64, None)


def test_synthetic_train_and_test_share_no_rows(monkeypatch, tmp_path):
    x_train, x_test, _ = _subsets(monkeypatch, tmp_path, _case())

    assert not {tuple(row) for row in x_train} & {tuple(row) for row in x_test}
