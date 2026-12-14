"""
Realistic hyper-parameter searches: one search per (model, dataset) pair, run
on every logical CPU of the machine.

Each search fits `n_candidates` seeded random points of its `space` on
`n_splits` shuffled folds. It runs `cpu_count() // threads_per_fit` fits at a
time, each with `threads_per_fit` threads: OpenMP and BLAS through joblib, and
`n_jobs` for the forests (joblib 1.6.0 doesn't limit this nested call, its next
release does, joblib/joblib#1825).

`threads_per_fit` is the smallest power of two that leaves at most 1 GiB to
each thread, given `fit_memory_gib`, the peak memory of a fit of the search.
So a search needs about 1 GiB per logical CPU on any machine, and a fit that
needs more memory gets more threads instead of fewer neighbors.

`fit_memory_gib` is the largest peak resident set size of a worker over the
candidates, for the fit and the scoring of one fold. It includes ~0.2 GiB for
the interpreter and its imports, and the input that joblib memory-maps in the
workers. Measured with scikit-learn 1.10 on a 2-socket Xeon (172 cores), with
the fits of the search running side by side. Measure it again when a space, a
number of folds or a dataset changes.

14 searches fit under 1 GiB (1 thread per fit). They have 640 to 2,560 fits,
enough to feed every logical CPU of a large server, and take ~11.5 CPU-hours
in total. The 8 others, on datasets of 0.5M to 11M rows, need 1.3 to 6.8 GiB
(2, 4 or 8 threads per fit). They have 3 folds and fewer candidates, at least
one fit per worker of a server with 344 logical CPUs, and take ~18 CPU-hours
in total.

The estimate next to each `n_splits` is the CPU time of the search (time x
threads of its fits). For the searches under 1 GiB it is extrapolated from the
first 8 candidates, on a Core Ultra X7 358H. For the others it comes from one
fold of every candidate on the Xeon, with all its cores busy.

Linear models mostly tune the preprocessing, which changes the shape of the
problem given to the solver (left at its default). Tree models mostly tune
their own hyper-parameters, plus the encoding of the categorical columns.

A `space` maps a pipeline parameter to its list of values. An entry whose
values are dicts sets several parameters at once (for example an encoding and
the options that only apply to it).
"""

import math

import numpy as np

from _utils.implementations import implementations_for_pixi_env

from sklbench.config import Algorithm, Data, HPTuning, HPTuningCase

# One run of the whole config already takes hours on a machine with few cores.
BENCH = {"n_runs": 2, "time_limit": 8 * 3600}

SPLINES = "preprocessor__numeric__"
ONE_HOT = "preprocessor__categorical__onehot__"
# With `preprocessing_kwargs={"nystroem": {}}`, the column transformer is one
# step of the preprocessor.
NYSTROEM_SPLINES = "preprocessor__columntransformer__numeric__"

# The encoder that groups the rare categories of HistGradientBoosting.
HGB_CATEGORIES = "preprocessor__columntransformer__categorical__"

# The linear preprocessing appends the target encoding of the categorical
# columns to their one-hot encoding.
WITH_OR_WITHOUT_TARGET_ENCODING = [{}, {"preprocessor__categorical__target": "drop"}]


def _tree_encodings(one_hot_max_categories):
    encoder = "preprocessor__encoder__"
    return [
        {f"{encoder}encoding": "ordinal", f"{encoder}min_frequency": 5},
        {f"{encoder}encoding": "ordinal", f"{encoder}min_frequency": 50},
        {f"{encoder}encoding": "target"},
        *(
            {f"{encoder}encoding": "one-hot", f"{encoder}max_categories": max_categories}
            for max_categories in one_hot_max_categories
        ),
    ]


def _logspace(start, stop, num):
    return [float(f"{value:.3g}") for value in np.logspace(start, stop, num)]


SEARCHES = [
    # LogisticRegression (lbfgs, the default solver)
    dict(
        estimator="LogisticRegression",
        dataset="bank_marketing",
        fit_memory_gib=0.4,
        preprocessing_kind="linear",
        n_candidates=512,
        n_splits=3,  # ~15 min
        estimator_params={"max_iter": 1000},
        space={
            f"{SPLINES}n_knots": [3, 5, 8, 12, 20, 30],
            f"{SPLINES}degree": [1, 2, 3],
            f"{ONE_HOT}max_categories": [4, 8, 16],
            "target_encoding": WITH_OR_WITHOUT_TARGET_ENCODING,
            "estimator__C": _logspace(-3, 3, 13),
        },
    ),
    dict(
        # Categorical columns only, with up to 7,500 categories each.
        estimator="LogisticRegression",
        dataset="amazon_employee_access",
        fit_memory_gib=0.69,
        preprocessing_kind="linear",
        n_candidates=256,
        n_splits=5,  # ~20 min
        estimator_params={"max_iter": 1000},
        space={
            f"{ONE_HOT}max_categories": [4, 8, 16, 32, 64, 128],
            f"{ONE_HOT}min_frequency": [1, 5, 20],
            "target_encoding": WITH_OR_WITHOUT_TARGET_ENCODING,
            "estimator__C": _logspace(-3, 3, 13),
        },
    ),
    dict(
        # 26 classes, numeric features only.
        estimator="LogisticRegression",
        dataset="letters",
        fit_memory_gib=0.3,
        preprocessing_kind="linear",
        n_candidates=128,
        n_splits=5,  # ~45 min
        estimator_params={"max_iter": 1000},
        space={
            f"{SPLINES}n_knots": [3, 5, 8, 12, 20],
            f"{SPLINES}degree": [1, 2, 3],
            "estimator__C": _logspace(-2, 4, 13),
        },
    ),
    dict(
        # 581k rows, 7 classes, 64 to 208 features after the preprocessing.
        estimator="LogisticRegression",
        dataset="covtype",
        fit_memory_gib=1.53,
        preprocessing_kind="linear",
        n_candidates=64,
        n_splits=3,  # ~4.2 h
        estimator_params={"max_iter": 1000},
        space={
            f"{SPLINES}n_knots": [5, 8, 12, 16],
            f"{SPLINES}degree": [1, 2, 3],
            "target_encoding": WITH_OR_WITHOUT_TARGET_ENCODING,
            "estimator__C": _logspace(-3, 0, 7),
        },
    ),
    # Ridge (solver="auto")
    dict(
        estimator="Ridge",
        dataset="california_housing",
        fit_memory_gib=0.55,
        preprocessing_kind="linear",
        preprocessing_kwargs={"nystroem": {}},
        n_candidates=512,
        n_splits=5,  # ~30 min
        space={
            f"{NYSTROEM_SPLINES}n_knots": [5, 10, 20, 40],
            f"{NYSTROEM_SPLINES}degree": [1, 2, 3],
            "preprocessor__nystroem__n_components": [100, 200, 400, 800],
            "preprocessor__nystroem__degree": [2, 3],
            "estimator__alpha": _logspace(-4, 2, 13),
        },
    ),
    dict(
        # Categorical columns with up to 3,300 categories.
        estimator="Ridge",
        dataset="medical_charges_nominal",
        fit_memory_gib=0.98,
        preprocessing_kind="linear",
        n_candidates=256,
        n_splits=5,  # ~20 min
        space={
            f"{SPLINES}n_knots": [5, 10, 20],
            f"{SPLINES}degree": [1, 2, 3],
            f"{ONE_HOT}max_categories": [4, 8, 16, 32],
            "target_encoding": WITH_OR_WITHOUT_TARGET_ENCODING,
            "estimator__alpha": _logspace(-3, 3, 7),
        },
    ),
    dict(
        # 81 numeric features: 243 to 2,106 after the splines.
        estimator="Ridge",
        dataset="superconduct",
        fit_memory_gib=0.89,
        preprocessing_kind="linear",
        n_candidates=256,
        n_splits=5,  # ~10 min
        space={
            f"{SPLINES}n_knots": [3, 4, 6, 8, 12, 16, 24],
            f"{SPLINES}degree": [1, 2, 3],
            "estimator__alpha": _logspace(-3, 3, 13),
        },
    ),
    dict(
        # 515k rows, 90 numeric features: 360 to 1,080 after the splines.
        estimator="Ridge",
        dataset="year_prediction_msd",
        fit_memory_gib=6.48,
        preprocessing_kind="linear",
        n_candidates=32,
        n_splits=3,  # ~1.8 h
        space={
            f"{SPLINES}n_knots": [4, 6, 8, 10],
            f"{SPLINES}degree": [1, 2, 3],
            "estimator__alpha": _logspace(-3, 3, 7),
        },
    ),
    # Random forests
    dict(
        estimator="RandomForestClassifier",
        dataset="kddcup09_churn",
        fit_memory_gib=0.66,
        preprocessing_kind="trees",
        preprocessing_kwargs={"tunable_encoding": True},
        n_candidates=128,
        n_splits=5,  # ~2.3 h
        estimator_params={"n_estimators": 100, "n_jobs": -1},
        space={
            "encoding": _tree_encodings(one_hot_max_categories=[4, 10]),
            "estimator__max_features": ["sqrt", 0.1, 0.3],
            "estimator__min_samples_leaf": [1, 5, 20, 50],
            "estimator__max_depth": [8, 16, None],
            "estimator__max_samples": [0.5, None],
        },
    ),
    dict(
        estimator="RandomForestRegressor",
        dataset="diamonds",
        fit_memory_gib=0.75,
        preprocessing_kind="trees",
        preprocessing_kwargs={"tunable_encoding": True},
        n_candidates=128,
        n_splits=5,  # ~1.3 h
        estimator_params={"n_estimators": 100, "n_jobs": -1},
        space={
            "encoding": _tree_encodings(one_hot_max_categories=[4, 8]),
            "estimator__max_features": [1.0, 0.5, 0.3],
            "estimator__min_samples_leaf": [1, 5, 20],
            "estimator__max_depth": [8, 16, None],
            "estimator__max_samples": [0.5, None],
        },
    ),
    dict(
        # Categorical columns only.
        estimator="RandomForestClassifier",
        dataset="amazon_employee_access",
        fit_memory_gib=0.35,
        preprocessing_kind="trees",
        preprocessing_kwargs={"tunable_encoding": True},
        n_candidates=128,
        n_splits=5,  # ~20 min
        estimator_params={"n_estimators": 100, "n_jobs": -1},
        space={
            "encoding": _tree_encodings(one_hot_max_categories=[8, 32]),
            "estimator__max_features": ["sqrt", 0.5, 1.0],
            "estimator__min_samples_leaf": [1, 2, 5, 20],
            "estimator__max_depth": [10, 20, None],
            "estimator__max_samples": [0.5, None],
        },
    ),
    # On the larger datasets, each tree is grown on a small sample of the rows.
    dict(
        estimator="RandomForestRegressor",
        dataset="year_prediction_msd",
        fit_memory_gib=1.53,
        n_candidates=64,
        n_splits=3,  # ~2 h
        estimator_params={"n_estimators": 50, "n_jobs": -1},
        space={
            "estimator__max_samples": [0.05, 0.1, 0.2],
            "estimator__max_features": [0.1, 0.2, 0.33],
            "estimator__min_samples_leaf": [1, 5, 20],
            "estimator__max_depth": [12, 20, None],
        },
    ),
    dict(
        estimator="RandomForestClassifier",
        dataset="susy",
        fit_memory_gib=2.87,
        n_candidates=32,
        n_splits=3,  # ~1.5 h
        estimator_params={"n_estimators": 30, "n_jobs": -1},
        space={
            "estimator__max_samples": [0.01, 0.02, 0.05],
            "estimator__max_features": ["sqrt", 0.5],
            "estimator__min_samples_leaf": [1, 5, 50],
            "estimator__max_depth": [12, 20, None],
        },
    ),
    # Extra-trees
    dict(
        estimator="ExtraTreesRegressor",
        dataset="california_housing",
        fit_memory_gib=0.85,
        n_candidates=512,
        n_splits=5,  # ~50 min
        estimator_params={"n_estimators": 200, "n_jobs": -1},
        space={
            "estimator__max_features": [1.0, 0.75, 0.5, 0.25],
            "estimator__min_samples_leaf": [1, 2, 5, 10, 20],
            "estimator__min_samples_split": [2, 10, 30],
            "estimator__max_depth": [8, 12, 16, 24, None],
            "estimator__bootstrap": [False, True],
        },
    ),
    dict(
        # Small data (1,460 rows), 43 categorical columns.
        estimator="ExtraTreesRegressor",
        dataset="ames_housing",
        fit_memory_gib=0.35,
        preprocessing_kind="trees",
        preprocessing_kwargs={"tunable_encoding": True},
        n_candidates=512,
        n_splits=5,  # ~2 h
        estimator_params={"n_estimators": 500, "n_jobs": -1},
        space={
            "encoding": _tree_encodings(one_hot_max_categories=[4, 10]),
            "estimator__max_features": [1.0, 0.5, 0.3, 0.1],
            "estimator__min_samples_leaf": [1, 2, 5, 10],
            "estimator__max_depth": [6, 10, 16, None],
            "estimator__bootstrap": [False, True],
        },
    ),
    dict(
        # Fully grown trees: the forest itself takes most of the memory of a fit.
        estimator="ExtraTreesRegressor",
        dataset="year_prediction_msd",
        fit_memory_gib=2.84,
        n_candidates=32,
        n_splits=3,  # ~1.7 h
        estimator_params={"n_estimators": 30, "n_jobs": -1},
        space={
            "estimator__max_features": [0.1, 0.2, 0.33],
            "estimator__min_samples_leaf": [1, 2, 5],
            "estimator__min_samples_split": [2, 10],
            "estimator__max_depth": [20, 30, None],
        },
    ),
    # HistGradientBoosting. No early stopping, so that the number of
    # iterations doesn't depend on the machine.
    dict(
        # Native categorical splits on 18 columns.
        estimator="HistGradientBoostingClassifier",
        dataset="kick",
        fit_memory_gib=0.33,
        preprocessing_kind="hgb",
        n_candidates=128,
        n_splits=5,  # ~40 min
        estimator_params={"early_stopping": False},
        space={
            f"{HGB_CATEGORIES}max_categories": [16, 64, 252],
            f"{HGB_CATEGORIES}min_frequency": [5, 20],
            "estimator__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "estimator__max_iter": [100, 200, 400],
            "estimator__max_leaf_nodes": [7, 15, 31, 63],
            "estimator__min_samples_leaf": [5, 20, 50],
            "estimator__l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
    dict(
        # Native categorical splits, on columns with up to 3,300 categories.
        estimator="HistGradientBoostingRegressor",
        dataset="medical_charges_nominal",
        fit_memory_gib=0.34,
        preprocessing_kind="hgb",
        n_candidates=128,
        n_splits=5,  # ~30 min
        estimator_params={"early_stopping": False},
        space={
            f"{HGB_CATEGORIES}max_categories": [16, 64, 252],
            f"{HGB_CATEGORIES}min_frequency": [5, 20],
            "estimator__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "estimator__max_iter": [100, 200, 400],
            "estimator__max_leaf_nodes": [15, 31, 63, 127],
            "estimator__min_samples_leaf": [5, 20, 50, 200],
            "estimator__l2_regularization": [0.0, 0.1, 1.0],
            "estimator__max_features": [0.5, 1.0],
        },
    ),
    dict(
        # 26 classes: 26 trees per iteration.
        estimator="HistGradientBoostingClassifier",
        dataset="letters",
        fit_memory_gib=0.25,
        preprocessing_kind="hgb",
        n_candidates=128,
        n_splits=5,  # ~1.2 h
        estimator_params={"early_stopping": False},
        space={
            "estimator__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "estimator__max_iter": [50, 100, 200],
            "estimator__max_leaf_nodes": [7, 15, 31],
            "estimator__min_samples_leaf": [5, 20, 50],
            "estimator__l2_regularization": [0.0, 0.1, 1.0],
            "estimator__max_features": [0.5, 1.0],
        },
    ),
    dict(
        estimator="HistGradientBoostingRegressor",
        dataset="year_prediction_msd",
        fit_memory_gib=1.29,
        preprocessing_kind="hgb",
        n_candidates=64,
        n_splits=3,  # ~1.4 h
        estimator_params={"early_stopping": False},
        space={
            "estimator__learning_rate": [0.05, 0.1, 0.2],
            "estimator__max_iter": [50, 100, 200],
            "estimator__max_leaf_nodes": [15, 31, 63, 127],
            "estimator__min_samples_leaf": [20, 50, 200],
            "estimator__l2_regularization": [0.0, 1.0],
            "estimator__max_features": [0.5, 1.0],
        },
    ),
    dict(
        # 5M rows.
        estimator="HistGradientBoostingClassifier",
        dataset="susy",
        fit_memory_gib=2.2,
        preprocessing_kind="hgb",
        n_candidates=32,
        n_splits=3,  # ~1.8 h
        estimator_params={"early_stopping": False},
        space={
            "estimator__learning_rate": [0.1, 0.2, 0.3],
            "estimator__max_iter": [25, 50, 100],
            "estimator__max_leaf_nodes": [31, 63, 127],
            "estimator__min_samples_leaf": [20, 100, 500],
            "estimator__l2_regularization": [0.0, 1.0],
        },
    ),
    dict(
        # 11M rows.
        estimator="HistGradientBoostingClassifier",
        dataset="higgs",
        fit_memory_gib=6.76,
        preprocessing_kind="hgb",
        n_candidates=16,
        n_splits=3,  # ~3.9 h
        estimator_params={"early_stopping": False},
        space={
            "estimator__learning_rate": [0.1, 0.2, 0.3],
            "estimator__max_iter": [25, 50, 100],
            "estimator__max_leaf_nodes": [31, 63, 127],
            "estimator__min_samples_leaf": [20, 200],
            "estimator__l2_regularization": [0.0, 1.0],
        },
    ),
]


def _candidates(space: dict, n_candidates: int, seed: int = 0) -> list[dict]:
    """`n_candidates` distinct points of `space`, the same on every machine
    (legacy `RandomState` streams don't change across numpy versions)."""
    names = sorted(space)
    shape = [len(space[name]) for name in names]
    n_points = int(np.prod(shape))
    if n_points < n_candidates:
        raise ValueError(f"The space has {n_points} points, fewer than {n_candidates}")
    indices = np.random.RandomState(seed).choice(n_points, size=n_candidates, replace=False)
    candidates = []
    # Kept in drawing order: sorted, the fits running at the same time would
    # share most of their parameters.
    for point in zip(*np.unravel_index(indices, shape)):
        candidate = {}
        for name, index in zip(names, point):
            value = space[name][index]
            candidate.update(value if isinstance(value, dict) else {name: value})
        candidates.append(candidate)
    return candidates


def _threads_per_fit(fit_memory_gib: float) -> int:
    """The smallest power of two that leaves at most 1 GiB to each thread."""
    return 2 ** max(0, math.ceil(math.log2(fit_memory_gib)))


def generate_cases() -> list[HPTuningCase]:
    # scikit-learn on CPU only for now.
    implementations = [
        implem
        for implem in implementations_for_pixi_env()
        if implem["library"] == "sklearn"
        and implem.get("data_library") is None
        and implem.get("device") in (None, "cpu")
    ]

    cases = []
    for search in SEARCHES:
        threads_per_fit = _threads_per_fit(search["fit_memory_gib"])
        for implem in implementations:
            cases.append(HPTuningCase(
                bench=BENCH,
                algorithm=Algorithm(
                    estimator=search["estimator"],
                    estimator_params={
                        name: threads_per_fit if (name, value) == ("n_jobs", -1) else value
                        for name, value in search.get("estimator_params", {}).items()
                    },
                ),
                data=Data(
                    dataset=search["dataset"],
                    preprocessing_kind=search.get("preprocessing_kind"),
                    preprocessing_kwargs=search.get("preprocessing_kwargs", {}),
                ),
                implementation=implem,
                hptuning=HPTuning(
                    candidates=_candidates(search["space"], search["n_candidates"]),
                    cv="kfold",
                    n_splits=search["n_splits"],
                    threads_per_fit=threads_per_fit,
                    random_state=3198,
                ),
            ))
    return cases
