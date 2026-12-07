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
from sklbench.config import EstimatorCase
from sklbench.config.models.estimator import Data
from sklbench.runners.datasets import dataset_facts, load_raw_data
from sklbench.runners.datasets.loaders import dataset_loading_functions
from sklbench.runners.datasets.preprocessing import (
    split_and_preprocess_data,
    split_data,
    task_preprocessing_kwargs,
)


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
    # A search and a single fit must be comparable too.
    raw, _ = load_raw_data(_case().data, random_state=1)
    search = [raw[name] for name in ("x_train", "x_test", "y_train")]

    for other in (sklearnex, search):
        for subset, other_subset in zip(reference, other):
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
    description = {"default_split": {"test_size": 0.25, "random_state": 3}}
    loader = lambda raw_data_cache: ({"x": x, "y": rng.normal(size=n_samples)}, dict(description))
    monkeypatch.setitem(dataset_loading_functions, "mixed", loader)
    monkeypatch.setenv("SKLBENCH_DATA_CACHE", str(tmp_path / "data_cache"))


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
        facts = {"dataset": dataset_facts(case.data), "sklearn_version": sklearn_version}
        x_train, x_test, _ = _subsets(monkeypatch, tmp_path, case, **facts)
        for subset in (x_train, x_test):
            assert subset.shape[1] == 20
            assert subset.dtype == np.float32 and subset.flags.f_contiguous


@pytest.mark.parametrize("kind", [None, "trees", "linear", "hgb"])
def test_a_search_and_a_single_fit_preprocess_the_same_way(monkeypatch, tmp_path, mixed_dataset, kind):
    """The script spells out its preprocessing, the search runner builds it
    from `PREPROCESSORS`."""
    case = _case()
    case.data = Data(dataset="mixed", preprocessing_kind=kind)
    facts = {
        "dataset": dataset_facts(case.data),
        "sklearn_version": [int(part) for part in sklearn.__version__.split(".")[:2]],
    }

    x_train, x_test, y_train = _subsets(monkeypatch, tmp_path, case, repeat=1, **facts)

    raw, description = load_raw_data(case.data)
    search = split_and_preprocess_data(
        raw,
        default_split=description["default_split"],
        preprocessing_kind=kind,
        preprocessing_kwargs=task_preprocessing_kwargs(kind, "regression"),
        random_state=1,
    )
    assert len(x_train) == 225
    np.testing.assert_array_equal(y_train, search["y_train"])
    for subset, other in ((x_train, search["x_train"]), (x_test, search["x_test"])):
        pd.testing.assert_frame_equal(pd.DataFrame(subset), pd.DataFrame(other))


@pytest.mark.parametrize("split_kwargs", [None, {"test_size": 0.3}])
def test_train_and_test_partition_the_data(split_kwargs):
    rows = np.arange(100)
    data = {"x": rows.reshape(-1, 1), "y": rows}

    split = split_data(data, split_kwargs=split_kwargs, default_split=None, random_state=1)

    train, test = set(split["x_train"].ravel()), set(split["x_test"].ravel())
    assert not train & test
    assert train | test == set(rows)
    # Features and target stay aligned through the split.
    np.testing.assert_array_equal(split["x_train"].ravel(), split["y_train"])


def test_synthetic_train_and_test_share_no_rows(monkeypatch, tmp_path):
    x_train, x_test, _ = _subsets(monkeypatch, tmp_path, _case())

    assert not {tuple(row) for row in x_train} & {tuple(row) for row in x_test}
