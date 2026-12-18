import numpy as np
from sklearn.metrics import roc_auc_score

from ablation import SETTINGS, data, hgb, cat_cols


def native_up_to(max_card):
    def run(s, Xtr, ytr, Xte):
        Xtr, Xte = Xtr.copy(), Xte.copy()
        for c in cat_cols(Xtr):
            if Xtr[c].nunique() > max_card:
                Xtr[c] = Xtr[c].astype("float64")
                Xte[c] = Xte[c].astype("float64")
        model = hgb(s).fit(Xtr, ytr)
        return model.predict_proba(Xte)[:, 1]
    return run


for max_card in [5, 20, 50, 100]:
    cells = []
    for s_name, s in SETTINGS.items():
        aucs = [roc_auc_score(yte, native_up_to(max_card)(s, Xtr, ytr, Xte)) for Xtr, Xte, ytr, yte in data.values()]
        cells.append(f"{np.mean(aucs):.4f} ±{np.std(aucs):.4f}")
    print(f"hgb native cats only if <= {max_card:3d} categories: " + "   ".join(cells), flush=True)
