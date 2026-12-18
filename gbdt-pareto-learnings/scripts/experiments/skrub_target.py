"""skrub's TableVectorizer with TargetEncoder instead of StringEncoder for the
high-cardinality columns, on the same raw splits as skrub_baseline.py."""
import os

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from skrub import TableVectorizer, ToCategorical, tabular_pipeline

from skrub_baseline import BENCH_PARAMS, SEEDS, SETTINGS, load_raw, score


def target_encoder():
    return TargetEncoder(target_type="binary", random_state=0)


def pipeline(hgb, low_cardinality):
    vectorizer = TableVectorizer(low_cardinality=low_cardinality, high_cardinality=target_encoder())
    return make_pipeline(vectorizer, hgb)


print("GOMP_SPINCOUNT =", os.environ.get("GOMP_SPINCOUNT"))
raw = [load_raw(seed) for seed in SEEDS]
hgb_settings = {"default (early stopping on)": {}} | {
    name: {**setting, **BENCH_PARAMS} for name, setting in SETTINGS.items()
}
for name, params in hgb_settings.items():
    print(f"\n{name}:")
    print("  <= 40 native, > 40 StringEncoder (skore)", score(
        lambda: tabular_pipeline(HistGradientBoostingClassifier(**params)), raw))
    print("  <= 40 native, > 40 TargetEncoder        ", score(
        lambda: pipeline(HistGradientBoostingClassifier(**params), ToCategorical()), raw))
    print("  all TargetEncoder                       ", score(
        lambda: pipeline(HistGradientBoostingClassifier(**params), target_encoder()), raw))
