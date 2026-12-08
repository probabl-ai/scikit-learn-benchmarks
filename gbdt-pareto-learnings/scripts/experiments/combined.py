import time
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

from ablation import SETTINGS, data, hgb, lgbm, xgb, cat_cols


def representations(Xtr, ytr, Xte, native, plain, target):
    """Builds the categorical columns' representations from the "hgb"
    preprocessed frames: native `category` columns, their codes as floats,
    and/or cross-fitted target encodings."""
    cats = cat_cols(Xtr)
    out_tr, out_te = Xtr.drop(columns=cats), Xte.drop(columns=cats)
    if native:
        out_tr[cats], out_te[cats] = Xtr[cats], Xte[cats]
    if plain:
        for c in cats:
            out_tr[f"{c}_plain"] = Xtr[c].astype("float64")
            out_te[f"{c}_plain"] = Xte[c].astype("float64")
    if target:
        enc = TargetEncoder(target_type="binary", random_state=0)
        tr = enc.fit_transform(Xtr[cats].astype("float64"), ytr)
        te = enc.transform(Xte[cats].astype("float64"))
        for i, c in enumerate(cats):
            out_tr[f"{c}_target"], out_te[f"{c}_target"] = tr[:, i], te[:, i]
    return out_tr, out_te


VARIANTS = {
    "native (benchmark)": dict(native=True, plain=False, target=False),
    "plain": dict(native=False, plain=True, target=False),
    "target": dict(native=False, plain=False, target=True),
    "plain + target": dict(native=False, plain=True, target=True),
    "native + target": dict(native=True, plain=False, target=True),
    "native + plain + target": dict(native=True, plain=True, target=True),
}
MODELS = {"hgb": hgb, "lgbm": lgbm, "xgb": lambda s: xgb(s)}

print(f"{'model':5s} {'categorical features':26s}" + "".join(f"{s:>20s}" for s in SETTINGS), flush=True)
for model_name, make in MODELS.items():
    for variant, flags in VARIANTS.items():
        cells = []
        for s in SETTINGS.values():
            aucs, t0 = [], time.perf_counter()
            for Xtr, Xte, ytr, yte in data.values():
                a, b = representations(Xtr, ytr, Xte, **flags)
                aucs.append(roc_auc_score(yte, make(s).fit(a, ytr).predict_proba(b)[:, 1]))
            cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f}")
        print(f"{model_name:5s} {variant:26s}" + "".join(f"{c:>20s}" for c in cells), flush=True)
