TASK_TO_ESTIMATOR_SUFFIXES = {
    "classification": ["Classifier", "LogisticRegression", "SVC"],
    "regression": [
        "Regressor",
        "LinearRegression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SVR",
    ],
    "clustering": ["DBSCAN", "KMeans"],
    "decomposition": ["PCA"],
    "manifold": ["TSNE"],
    "search": ["NearestNeighbors"],
    "utility": ["BasicStatistics", "Covariance"],
}


def estimator_to_task(estimator_name: str) -> str:
    """Maps estimator name to machine learning task based on listed estimator postfixes"""
    for task, postfixes_list in TASK_TO_ESTIMATOR_SUFFIXES.items():
        if any(estimator_name.endswith(postfix) for postfix in postfixes_list):
            return task
    return "unknown"
