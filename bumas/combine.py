"""Turn per-record features into calibrated membership log-odds.

1. Per-author centring (named owners): every feature minus the mean of the owner's known non-member records
   (leave-one-out for those records themselves), so author style/difficulty cancels out.
2. A logistic model per (kind, named) segment, trained on known with source-grouped CV: out-of-fold logits for
   known, averaged fold models for test.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = ["id", "split", "kind", "source_type", "source", "named", "pattern", "member"]


def feature_cols(f, kind):
    g = f[f.kind == kind]
    return [c for c in f.columns if c not in META and g[c].notna().all()]


def center_by_author(f, cols):
    """Subtract the owner's known non-member mean (leave-one-out for known non-members). Singletons unchanged."""
    f = f.copy()
    ref = (f.split == "known") & (f.member == 0) & f.named
    s = f[ref].groupby("source")[cols].sum()
    n = f[ref].groupby("source").size()
    for c in cols:
        tot, cnt = f["source"].map(s[c]), f["source"].map(n)
        loo = np.where(ref, (tot - f[c]) / (cnt - 1), tot / cnt)
        f[c] = np.where(f.named, f[c] - loo, f[c])
    return f


def oof_logits(f, cols, C=0.1, n_splits=5, seed=0):
    """Logistic model on the known part of f. Returns logits for all rows: OOF for known, fold-average for test."""
    kn, te = f[f.split == "known"], f[f.split == "test"]
    out = pd.Series(np.nan, index=f.index)
    test_sum = np.zeros(len(te))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in cv.split(kn, kn.member, kn.source):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        m.fit(kn.iloc[tr][cols], kn.iloc[tr].member)
        out.iloc[np.flatnonzero(f.split == "known")[va]] = m.decision_function(kn.iloc[va][cols])
        test_sum += m.decision_function(te[cols])
    out[te.index] = test_sum / n_splits
    return out
