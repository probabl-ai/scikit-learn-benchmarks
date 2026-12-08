import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

# shuttle: 58,000 samples, 9 numeric features, 7 classes, smallest class has 10 samples.
X, y = fetch_openml(data_id=40685, return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0
)

clf = HistGradientBoostingClassifier(random_state=0).fit(X_train, y_train)

max_leaf = max(
    abs(node["value"])
    for predictors in clf._predictors
    for predictor in predictors
    for node in predictor.nodes
    if node["is_leaf"]
)
print(f"n_iter_: {clf.n_iter_}")
print(f"largest leaf value: {max_leaf:.0f}")
print(f"validation loss per iteration: {np.round(-clf.validation_score_[:12], 3)}")
proba = clf.predict_proba(X_test)
print(f"test log loss: {log_loss(y_test, proba):.4f}")
print(f"test accuracy: {accuracy_score(y_test, clf.classes_[proba.argmax(1)]):.4f}")
