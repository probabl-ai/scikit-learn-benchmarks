**Title:** HistGradientBoostingClassifier diverges with default parameters on classes with very few samples

### Describe the bug

With the log loss, a leaf's value is the Newton step `-G / (H + l2_regularization)`. Nothing bounds it when the sum of hessians `H` is tiny, which happens on samples the model already predicts with near-certainty, for instance samples of a rare class after the first trees. HGB then grows leaves with values in the thousands, the training and validation losses go up, and the model ends much worse than it should.

It happens with default parameters on the public `shuttle` dataset (7 classes, the smallest one has 10 samples) and on the binary `fraud` dataset (0.17% positives), and with `learning_rate=0.05` on `covtype` in about 1 out of 4 random seeds.

### Steps/Code to Reproduce

```python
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
```

### Expected Results

A test log loss around 0.001, like XGBoost and CatBoost with their default parameters (0.0009 and 0.0004, mean over 5 seeds).

### Actual Results

```
n_iter_: 11
largest leaf value: 4998
validation loss per iteration: [0.666 0.471 0.736 0.642 2.198 1.858 6.716 5.558 3.618 4.398 7.979 9.238]
test log loss: 0.2131
test accuracy: 0.9946
```

The validation loss is lowest after the first iteration, then explodes, and early stopping ends the fit after 11 iterations.

### Why it happens

In the first trees, a leaf containing only samples of the rare class gets a Newton step of about `1/p`, where `p` is the class prior (here up to ~5,800). After shrinkage that is still a huge step, so these samples get predicted with near-certainty. Their hessians `p(1 - p)` become tiny in every class, and any leaf that mixes them with even a few misclassified samples gets a huge `-G/H`. On covtype I dumped the first such leaf: 22 samples, 8 of the leaf's class, `G = -8.0`, `H = 0.012`, so a raw step of 643, while the step that minimizes the leaf's loss is about 7. It cascades from there: leaf values reach 10^5 and the training loss goes up.

`min_hessian_to_split=1e-3` (hardcoded) is the only guard, and with 20 samples per leaf it still allows `|G/H|` in the thousands.

### Other libraries

On shuttle, with each library's defaults (only the number of threads set to 1), mean over 5 seeds:

| | test log loss | test accuracy |
| --- | --- | --- |
| HistGradientBoostingClassifier | 0.257 | 0.9933 |
| LightGBM | 2.784 | 0.9227 |
| XGBoost | 0.0009 | 0.9998 |
| CatBoost | 0.0004 | 0.9999 |

LightGBM has the same weakness: its leaf output is also `-G/(H + lambda_l2)` with `min_sum_hessian_in_leaf=1e-3` and `max_delta_step` disabled by default. XGBoost is protected by `min_child_weight=1` (a minimum sum of hessians of 1 per leaf, 1000 times HGB's) and CatBoost by `l2_leaf_reg=3`.

### Possible fixes

1. Clip each leaf's Newton step to `[-max_delta_step, max_delta_step]` before shrinkage, like `max_delta_step` in XGBoost and LightGBM. For the log loss, raw predictions are log-odds, so a bound like 100 never matters on well-behaved data (it would not be appropriate for losses whose raw predictions are in the target's units, like the squared error).
2. Raise the minimum sum of hessians per leaf, like XGBoost's `min_child_weight=1`.
3. A non-zero default `l2_regularization`, like CatBoost.

I tested options 1 and 3. For option 1, I clipped the step in `TreeGrower._apply_shrinkage`, before multiplying by the learning rate, with a bound of 100.

On the cases that diverge today:

| | today | option 1, bound 100 | option 3, `l2_regularization=0.1` | option 3, `l2_regularization=1` |
| --- | --- | --- | --- | --- |
| shuttle, default parameters, test log loss (5 seeds) | 0.257 | 0.0012 | 0.0012 | 0.0007 |
| fraud (binary, 0.17% positives), default parameters, test ROC AUC (5 seeds) | 0.771 | 0.956 | 0.947 | 0.980 |
| covtype, the 10 diverging fits, test ROC AUC | 0.973 to 0.995 | 0.9966 to 0.9969 | 0.9966 to 0.9970 | 0.9965 to 0.9967 |

On covtype, I used `learning_rate=0.05`, `max_leaf_nodes=63`, 500 iterations and no early stopping, with the train/test split seed equal to `random_state`. Out of 20 seeds, 5 diverge today with ordinal-encoded categorical columns and 4 with target-encoded ones, ending at a test ROC AUC of 0.973 to 0.988 instead of ~0.997.

Where nothing diverges (letter, satimage, pendigits and connect-4 for multiclass, with `max_iter=2000` and `n_iter_no_change=20`; kddcup09_churn, bank_marketing, kick and amazon_employee_access for binary, with default parameters; 5 seeds each):

- Option 1 changes nothing: the bound is never reached (the largest leaf values stay below 3), so the fitted models are identical, seed by seed.
- Option 3 changes every model. The binary ROC AUCs move by 0.0035 at most. On the multiclass datasets, the test log loss improves (letter: 0.129 → 0.121 with 0.1, 0.120 with 1; pendigits: 0.043 → 0.039, 0.035) with a similar accuracy, but early stopping then runs many more iterations (letter: 110 → 234, 452; pendigits: 77 → 327, 1049), so fits get slower.

So option 1 is the minimal fix, while option 3 is more effective on the diverging datasets and improves the log loss elsewhere, at the cost of changing every model and, with early stopping, sometimes many more iterations. I haven't tested option 2.

### Versions

scikit-learn 1.9.1 (conda-forge), Python 3.14, Linux. On covtype, the same divergence also happens with the branch of #34935 (based on main).
