import time
from sklearn.ensemble import HistGradientBoostingClassifier
from skrub import tabular_pipeline
from skrub_baseline import load_raw

X_train, X_test, y_train, y_test = load_raw(0)
pipe = tabular_pipeline(HistGradientBoostingClassifier())
vectorizer = pipe[0]
t0 = time.perf_counter(); Xt = vectorizer.fit_transform(X_train, y_train); t1 = time.perf_counter()
print(f"TableVectorizer fit_transform: {t1 - t0:.1f}s -> {Xt.shape[1]} features")
names = {type(t).__name__ for t in vectorizer.transformers_.values()} if hasattr(vectorizer, "transformers_") else None
print("encoders used:", sorted(vectorizer.kind_to_columns_.keys()) if hasattr(vectorizer, "kind_to_columns_") else names)
for kind, cols in getattr(vectorizer, "kind_to_columns_", {}).items():
    print(f"  {kind}: {len(cols)} columns")
t0 = time.perf_counter(); pipe[1].fit(Xt, y_train); print(f"HGB fit on vectorized data: {time.perf_counter() - t0:.1f}s")
