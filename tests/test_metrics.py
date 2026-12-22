"""Quality metrics must tell a perfect model from a useless one. They decide whether
two implementations are flagged as not equivalent on the dashboards."""

import numpy as np
import pytest

from sklbench_script_lib.metrics import get_subset_metrics_of_estimator, sampled_labels


class Classifier:
    def __init__(self, proba):
        self.proba = proba

    def predict_proba(self, x):
        return self.proba


class Regressor:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, x):
        return self.predictions


class Clusterer:
    def __init__(self, labels):
        self.labels = labels

    def predict(self, x):
        return self.labels


X = np.random.default_rng(0).normal(size=(200, 3))


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classification_metrics(n_classes):
    y = np.arange(200) % n_classes
    almost_sure = np.eye(n_classes)[y] * 0.97 + 0.03 / n_classes
    uniform = np.full((200, n_classes), 1 / n_classes)

    perfect = get_subset_metrics_of_estimator("classification", "inference", Classifier(almost_sure), (X, y))
    useless = get_subset_metrics_of_estimator("classification", "inference", Classifier(uniform), (X, y))

    assert perfect["ROC AUC"] == pytest.approx(1)
    assert useless["ROC AUC"] == pytest.approx(0.5)
    assert perfect["logloss"] < useless["logloss"]
    assert perfect["Brier score"] < useless["Brier score"]


def test_regression_metrics():
    y = np.linspace(0, 1, 200)

    perfect = get_subset_metrics_of_estimator("regression", "inference", Regressor(y), (X, y))
    mean = get_subset_metrics_of_estimator("regression", "inference", Regressor(np.full(200, y.mean())), (X, y))

    assert perfect["R2"] == pytest.approx(1) and perfect["RMSE"] == pytest.approx(0)
    assert mean["R2"] == pytest.approx(0) and mean["RMSE"] > 0


def test_clustering_metrics():
    clusters = np.arange(200) % 2
    separated = X + 100 * clusters[:, None]
    independent = np.arange(200) % 4 // 2

    perfect = get_subset_metrics_of_estimator("clustering", "inference", Clusterer(clusters), (separated, clusters))
    useless = get_subset_metrics_of_estimator("clustering", "inference", Clusterer(independent), (separated, clusters))

    # Lower is better.
    assert perfect["Davies-Bouldin score"] < 0.1 < useless["Davies-Bouldin score"]


def test_clustering_metrics_without_predict():
    class LabelsOnly:
        labels_ = np.array([0, 0, 1, 1, 2, -1, -1, 2])

    metrics = get_subset_metrics_of_estimator("clustering", "training", LabelsOnly(), (X[:8], np.zeros(8)))
    assert metrics == {"n_clusters": 3, "noise ratio": 0.25}
    assert get_subset_metrics_of_estimator("clustering", "inference", LabelsOnly(), (X[:8], np.zeros(8))) == {}


def test_sampled_labels_are_those_of_the_same_rows():
    class LabelsOnly:
        def __init__(self, labels):
            self.labels_ = labels

    labels = np.random.default_rng(0).integers(-1, 50, size=10_000)
    sample = np.array(sampled_labels(LabelsOnly(labels)).split(), dtype=int)
    # Another implementation finds the same clusters, numbered differently.
    renumbered = np.array(sampled_labels(LabelsOnly(labels + 100)).split(), dtype=int)

    assert 1000 <= len(sample) < len(labels)
    assert set(sample) == set(labels)
    np.testing.assert_array_equal(renumbered, sample + 100)


def test_kmeans_labels_are_not_sampled():
    class KMeans(Clusterer):
        labels_ = np.array([0, 1])

    assert sampled_labels(KMeans(None)) is None


def test_pca_metrics_are_the_kept_variance():
    class Decomposition:
        explained_variance_ratio_ = np.array([0.5, 0.25])

    metrics = get_subset_metrics_of_estimator("decomposition", "training", Decomposition(), (X, np.zeros(200)))
    assert list(metrics.values()) == [0.75]


def test_neighbors_are_not_scored_on_their_training_set():
    class KNeighborsClassifier(Classifier):
        pass

    y = np.arange(200) % 2
    model = KNeighborsClassifier(np.eye(2)[y])
    assert get_subset_metrics_of_estimator("classification", "training", model, (X, y)) == {}
    assert get_subset_metrics_of_estimator("classification", "inference", model, (X, y))["ROC AUC"] == 1
