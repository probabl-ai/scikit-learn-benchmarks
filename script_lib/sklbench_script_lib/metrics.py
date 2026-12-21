import numpy as np
import scipy.sparse as sp
from sklearn.metrics import (
    brier_score_loss,
    davies_bouldin_score,
    log_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

N_SAMPLED_LABELS = 2000


def get_subset_metrics_of_estimator(
    task, stage, estimator_instance, data
) -> dict[str, float]:
    # brute kNN with transfer between training and inference stages
    # is required for recall metric calculation of search task
    global _brute_knn

    metrics = dict()
    # Note: use `x` and `y` when calling estimator methods,
    # and `x_compat` and `y_compat` for compatibility with sklearn metrics
    x, y = data
    x_compat = convert_to_numpy(x)
    y_compat = convert_to_numpy(y)
    is_neighbors = type(estimator_instance).__name__.startswith("KNeighbors")
    if stage == "training" and is_neighbors:
        # Each training sample is its own nearest neighbor: the scores would mean
        # little, and take much longer than the benchmark.
        return metrics
    if task == "classification":
        if not hasattr(estimator_instance, "predict_proba"):
            raise NotImplementedError()
        y_pred_proba = convert_to_numpy(estimator_instance.predict_proba(x))
        if y_pred_proba.shape[1] > 2:
            # Accelerated multiclass predict_proba (e.g. sklearnex/oneDAL)
            # can drift enough from summing to exactly 1 across classes at
            # scale to trip roc_auc_score's multiclass tolerance check.
            y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)
        binary_proba = y_pred_proba[:, 1] if y_pred_proba.shape[1] == 2 else y_pred_proba
        roc_auc = roc_auc_score(
            y_compat,
            binary_proba,
            multi_class="ovr",
        )
        metrics.update(
            {
                "ROC AUC": float(roc_auc),
                "Brier score": float(brier_score_loss(y_compat, binary_proba)),
                "logloss": float(log_loss(y_compat, y_pred_proba)),
            }
        )
        if is_neighbors:
            # Many probabilities are exactly 0, and the log loss mostly depends on how
            # they are clipped, which differs between float32 and float64.
            del metrics["logloss"]
    elif task == "regression":
        y_pred = convert_to_numpy(estimator_instance.predict(x))
        metrics.update(
            {
                "RMSE": float(mean_squared_error(y_compat, y_pred) ** 0.5),
                "R2": float(r2_score(y_compat, y_pred)),
            }
        )
    elif task == "decomposition":
        # Not the log-likelihood of `score`, which the PCA of cuML doesn't have.
        if stage == "training" and hasattr(estimator_instance, "explained_variance_ratio_"):
            ratios = convert_to_numpy(estimator_instance.explained_variance_ratio_)
            metrics["explained variance ratio"] = float(ratios.sum())
    elif task == "clustering":
        if hasattr(estimator_instance, "inertia_"):
            # cuML's transform returns squared distances before 26.10.
            nearest = convert_to_numpy(estimator_instance.transform(x)).min(axis=1)
            metrics["inertia"] = float(np.square(nearest).sum())
        if hasattr(estimator_instance, "predict"):
            # Davies-Bouldin needs dense X, too big to build for sparse text data.
            if not sp.issparse(x_compat):
                y_pred = convert_to_numpy(estimator_instance.predict(x))
                metrics["Davies-Bouldin score"] = float(davies_bouldin_score(x_compat, y_pred))
        elif stage == "training" and hasattr(estimator_instance, "labels_"):
            # No predict (DBSCAN, HDBSCAN): describe the labels of the training set. The
            # dashboards also compare them between implementations, see `sampled_labels`.
            labels = convert_to_numpy(estimator_instance.labels_)
            metrics.update(
                {
                    "n_clusters": int(labels.max() + 1),
                    "noise ratio": float((labels < 0).mean()),
                }
            )
    elif task == "manifold":
        if hasattr(estimator_instance, "kl_divergence_") and stage == "training":
            metrics.update(
                {"Kullback-Leibler divergence": float(estimator_instance.kl_divergence_)}
            )
    elif task == "search":
        if stage == "training":
            from sklearn.neighbors import NearestNeighbors

            _brute_knn = NearestNeighbors(algorithm="brute").fit(x_compat)
        else:
            recall_degree = 10
            ground_truth_neighbors = _brute_knn.kneighbors(
                x_compat, recall_degree, return_distance=False
            )
            predicted_neighbors = convert_to_numpy(
                estimator_instance.kneighbors(x, recall_degree, return_distance=False)
            )
            n_relevant = 0
            for i in range(ground_truth_neighbors.shape[0]):
                n_relevant += len(
                    np.intersect1d(ground_truth_neighbors[i], predicted_neighbors[i])
                )
            recall = (
                n_relevant
                / ground_truth_neighbors.shape[0]
                / ground_truth_neighbors.shape[1]
            )
            metrics.update({f"recall@{recall_degree}": recall})
    if (
        hasattr(estimator_instance, "support_vectors_")
        and estimator_instance.support_vectors_ is not None
    ):
        metrics.update({"support vectors": len(estimator_instance.support_vectors_)})
    return metrics


def sampled_labels(estimator) -> str | None:
    """Space-separated labels of a fixed random sample of the training set, for the
    dashboards to compute the adjusted Rand index between two implementations: a
    given repeat fits the same rows in all of them.

    `None` for the estimators with a `predict`, like KMeans: two seeds find clusters
    that differ a lot with the same inertia, so their labels say little."""
    if hasattr(estimator, "predict") or not hasattr(estimator, "labels_"):
        return None
    labels = convert_to_numpy(estimator.labels_)
    if len(labels) > N_SAMPLED_LABELS:
        # The stream of `RandomState` is the same in all numpy versions.
        labels = labels[np.random.RandomState(0).choice(len(labels), N_SAMPLED_LABELS, replace=False)]
    return " ".join(str(int(label)) for label in labels)


def convert_to_numpy(a, dp_compat=False) -> np.ndarray:
    if dp_compat and ("dpctl" in str(type(a)) or "dpnp" in str(type(a))):
        return a
    if isinstance(a, np.ndarray) or sp.issparse(a):
        return a
    elif hasattr(a, "to_numpy"):
        return a.to_numpy()
    elif hasattr(a, "asnumpy"):
        return a.asnumpy()
    elif "dpnp" in str(type(a)):
        import dpnp

        return dpnp.asnumpy(a)
    elif "torch.Tensor" in str(type(a)):
        return a.detach().cpu().numpy()
    elif "cupy.ndarray" in str(type(a)):
        return a.get()
    else:
        raise ValueError("Unable to convert data to numpy.ndarray")
