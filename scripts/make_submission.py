"""Build a submission: calibrated membership log-odds for every test record.

Singletons (forum posts, web photos): out-of-fold-calibrated logistic model on the record's features.
Named owners: per-author centred features -> record log-likelihood ratios -> summed over the owner's test records
(dataset inference) and combined with a prior of the owner's pattern; every record of an owner gets the owner's
posterior (membership of an owner's test set is all-or-nothing in the data) plus a tiny record-level tie-break.
"""
import argparse

import numpy as np
import pandas as pd

from bumas.combine import center_by_author, feature_cols, oof_logits
from bumas.data import CACHE, DATA
from bumas.metrics import tpr_at_fpr

PATTERN_PRIOR = {"A": 0.2, "B": 0.05, "C": 0.95}
C_REG = {"text": 0.1, "photo": 0.01}
# photos: the full feature set is too noisy for ~250 members; a hand-picked set of the strongest calibrated ones
PHOTO_COLS = ["IH_ratio", "IR_ratio", "CR_ratio", "I_mk50", "IS_ratio", "IB_ratio", "IH_diff"]
# the in-domain reference helps named photographers (CV tpr5 0.14 -> 0.29) but not single web photos
PHOTO_COLS_NAMED = PHOTO_COLS + ["ID_diff", "ID_ratio", "ID_dq75"]


def text_cols(f):
    """All text features; the 4-fold in-domain reference (TD4) replaces the 2-fold one (TD), CV tpr5 0.875 -> 0.902."""
    return [c for c in feature_cols(f, "text") if not c.startswith("TD_")]


def logit(p):
    return np.log(p / (1 - p))


def build(f, shrink):
    scores = []
    for kind in ["text", "photo"]:
        for named in [False, True]:
            cols = text_cols(f) if kind == "text" else PHOTO_COLS_NAMED if named else PHOTO_COLS
            g = center_by_author(f[f.kind == kind], cols)
            s = g[g.named == named].copy()
            s["lg"] = oof_logits(s, cols, C=C_REG[kind])
            k = (s.split == "known") & ~s.fsd_fit
            train_prev = s.member[k].mean()
            print(f"{kind:5s} {'named ' if named else 'single'} OOF tpr5={tpr_at_fpr(s.lg[k], s.member[k]):.3f}")
            t = s[s.split == "test"].copy()
            if named:
                t["llr"] = t.lg - logit(train_prev)
                src = t.groupby("source").llr.sum() * shrink
                t["score"] = t.pattern.map(lambda p: logit(PATTERN_PRIOR[p])) + t.source.map(src) + 1e-3 * t.lg
            else:  # FSD fit records were all non-members: move the logits back to the full known prevalence
                full_prev = s.member[s.split == "known"].mean()
                t["score"] = t.lg - logit(train_prev) + logit(full_prev)
            scores.append(t[["id", "score", "kind", "named", "pattern"]])
    return pd.concat(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--shrink", type=float, default=0.3)
    args = ap.parse_args()
    f = pd.read_parquet(CACHE / "features.parquet")
    sub = build(f, args.shrink)
    test_ids = pd.read_csv(DATA / "sample_submission.csv").id
    assert set(sub.id) == set(test_ids) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub[["id", "score"]].to_csv(f"submissions/{args.name}.csv", index=False)
    top = sub.sort_values("score", ascending=False)
    print("expected positives at p>0.5:", (top.score > 0).sum())
    print(top.head(1500).groupby(["kind", "named", "pattern"]).size())


if __name__ == "__main__":
    main()
