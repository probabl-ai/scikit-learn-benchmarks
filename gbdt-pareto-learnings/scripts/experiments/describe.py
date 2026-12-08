import numpy as np
from data import load

X_train, X_test, y_train, y_test = load(0)
cat = list(X_train.select_dtypes("category").columns)
num = [c for c in X_train.columns if c not in cat]
print("train", X_train.shape, "test", X_test.shape, "positive rate", y_train.mean().round(4))
card = sorted(((X_train[c].nunique(), c) for c in cat), reverse=True)
print("categorical columns:", len(cat), "cardinalities (top 12):", [n for n, _ in card[:12]])
print("  #cat cols with >50 cats:", sum(n > 50 for n, _ in card), " with <=2:", sum(n <= 2 for n, _ in card))
miss = X_train[num].isna().mean()
print("numeric columns:", len(num), " fully missing:", int((miss == 1).sum()), " >90% missing:", int((miss > .9).sum()), " no missing:", int((miss == 0).sum()))
print("constant numeric columns:", int((X_train[num].nunique() <= 1).sum()))
