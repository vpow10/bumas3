"""Evaluation metric of the portal (TPR at 5% FPR, tied scores cross the threshold together) and helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def tpr_at_fpr(scores, labels, max_fpr=0.05):
    """Vectorised equivalent of the server's `tpr_przy_5_fpr`."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]        # end of each tie group
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    ok = fp / (len(y) - y.sum()) <= max_fpr
    return float(tp[ok].max() / y.sum()) if ok.any() else 0.0


def report(df: pd.DataFrame, cols, label="member", groups=None):
    """AUC and TPR@5%FPR of every column (higher = member), optionally per group."""
    rows = []
    for key, g in ([("all", df)] if groups is None else df.groupby(groups)):
        if g[label].nunique() < 2:
            continue
        for c in cols:
            v = g[c].to_numpy(float)
            ok = np.isfinite(v)
            if g[label][ok].nunique() < 2:
                continue
            rows.append({"group": key, "feature": c, "n": int(ok.sum()),
                         "auc": roc_auc_score(g[label][ok], v[ok]), "tpr5": tpr_at_fpr(v[ok], g[label][ok])})
    return pd.DataFrame(rows)
