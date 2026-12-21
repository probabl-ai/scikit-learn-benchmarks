"""Param mapping for native cuML wrappers (no GPU / RAPIDS required)."""

import pytest

from sklbench_script_lib.wrappers.cuml_estimators import (
    map_dbscan_params,
    map_hdbscan_params,
    map_kmeans_params,
    map_logistic_regression_params,
    map_random_forest_params,
    map_ridge_params,
)


def test_logistic_regression_maps_sklearn_solvers_to_qn():
    mapped = map_logistic_regression_params(
        {"solver": "lbfgs", "C": 0.5, "max_iter": 100}
    )
    assert mapped["solver"] == "qn"
    assert mapped["C"] == 0.5
    assert mapped["max_iter"] == 100
    assert "penalty_normalized" not in mapped
    assert mapped["output_type"] == "numpy"


def test_logistic_regression_rejects_unknown_solver():
    with pytest.raises(ValueError, match="Unsupported LogisticRegression solver"):
        map_logistic_regression_params({"solver": "not-a-solver"})


def test_ridge_maps_cholesky_to_eig():
    mapped = map_ridge_params(
        {"solver": "cholesky", "alpha": 2.0, "tol": 1e-4, "max_iter": None}
    )
    assert mapped["solver"] == "eig"
    assert mapped["alpha"] == 2.0
    assert mapped["tol"] == 1e-4
    assert mapped["max_iter"] is None


def test_ridge_maps_lsqr_to_lsmr_and_keeps_auto():
    assert map_ridge_params({"solver": "lsqr"})["solver"] == "lsmr"
    assert map_ridge_params({"solver": "auto"})["solver"] == "auto"


def test_random_forest_maps_criterion_and_drops_n_jobs():
    mapped = map_random_forest_params(
        {
            "criterion": "gini",
            "n_jobs": -1,
            "max_leaf_nodes": 32,
            "max_depth": None,
            "n_estimators": 10,
        },
        default_split_criterion="gini",
    )
    assert mapped["split_criterion"] == "gini"
    assert mapped["max_leaves"] == 32
    assert mapped["max_depth"] is None
    assert "n_jobs" not in mapped
    assert "criterion" not in mapped


def test_random_forest_regressor_squared_error():
    mapped = map_random_forest_params(
        {"criterion": "squared_error"},
        default_split_criterion="mse",
    )
    assert mapped["split_criterion"] == "mse"


def test_kmeans_keeps_kmeanspp_and_one_restart():
    mapped = map_kmeans_params(
        {"init": "k-means++", "n_clusters": 5, "algorithm": "lloyd", "n_init": "auto"}
    )
    assert mapped["init"] == "k-means++"
    assert mapped["n_init"] == 1
    assert mapped["n_clusters"] == 5
    assert "algorithm" not in mapped

    explicit = map_kmeans_params({"init": "k-means++", "n_init": 1})
    assert explicit["init"] == "k-means++"
    assert explicit["n_init"] == 1


def test_dbscan_drops_the_cpu_only_parameters():
    mapped = map_dbscan_params({"eps": 0.1, "min_samples": 5, "n_jobs": -1, "algorithm": "auto"})
    assert mapped == {"eps": 0.1, "min_samples": 5, "output_type": "numpy"}


def test_hdbscan_min_samples_does_not_count_the_point_itself():
    assert map_hdbscan_params({"min_cluster_size": 5, "min_samples": 10})["min_samples"] == 9
    # scikit-learn's default is `min_cluster_size`.
    assert map_hdbscan_params({"min_cluster_size": 5, "min_samples": None})["min_samples"] == 4


def test_parameter_adapters_register_cuml():
    from sklbench.codegen.estimators import parameter_adapters

    for name in (
        "LogisticRegression",
        "Ridge",
        "RandomForestClassifier",
        "RandomForestRegressor",
        "KMeans",
        "DBSCAN",
        "HDBSCAN",
    ):
        assert ("cuml", name) in parameter_adapters
