"""Per-record MIA features from the cached per-token statistics. Every feature is oriented: higher = more member-like."""
import pickle
import zlib

import numpy as np
import pandas as pd

from bumas.data import CACHE

LP, MU, SD, ENT = 0, 1, 2, 3
KS = (10, 20, 50)


def load_tok(cond):
    with open(CACHE / f"tok_{cond}.pkl", "rb") as f:
        return pickle.load(f)


def low_mean(x, k):
    """Mean of the lowest k% values (Min-K%)."""
    n = max(1, int(round(len(x) * k / 100)))
    return float(np.sort(x)[:n].mean())


def seq_feats(a, prefix):
    """Reference-free features of one condition: -loss, Min-K%, Min-K%++."""
    a = a.astype(np.float32)
    lp = a[:, LP]
    z = (lp - a[:, MU]) / np.maximum(a[:, SD], 1e-3)
    f = {f"{prefix}_nll": -lp.mean(), f"{prefix}_mkpp": z.mean()}
    for k in KS:
        f[f"{prefix}_mk{k}"] = low_mean(lp, k)
        f[f"{prefix}_mkpp{k}"] = low_mean(z, k)
    return f


def pair_feats(t, r, prefix):
    """Target vs reference features: per-token gain d = log p_T - log p_R and its statistics."""
    lt, lr = t[:, LP].astype(np.float32), r[:, LP].astype(np.float32)
    d = lt - lr
    f = {f"{prefix}_diff": d.mean(), f"{prefix}_ratio": -(lt.mean() / lr.mean())}
    for q in (10, 25, 50, 75, 90):
        f[f"{prefix}_dq{q}"] = float(np.percentile(d, q))
    hard = lr <= np.percentile(lr, 20)          # tokens the base model found hard (HT-MIA style)
    f[f"{prefix}_dhard"] = float(d[hard].mean())
    f[f"{prefix}_dlow"] = low_mean(d, 20)        # tokens where fine-tuning helped least
    # entropy-calibrated surprisal: log p minus its expectation under the model's own distribution
    st, sr = lt + t[:, ENT].astype(np.float32), lr + r[:, ENT].astype(np.float32)
    f[f"{prefix}_surp"] = float((st - sr).mean())
    return f


def text_features(df):
    T, R = load_tok("T"), load_tok("R")
    rows = []
    for r in df[df.kind == "text"].itertuples():
        t, rr = T[r.id], R[r.id]
        f = {"id": r.id, "n_tok": len(t)}
        f |= seq_feats(t, "T") | seq_feats(rr, "R") | pair_feats(t, rr, "TR")
        f["T_zlib"] = -(-t[:, LP].astype(np.float32).sum() / len(zlib.compress(r.text.encode())))
        rows.append(f)
    return pd.DataFrame(rows)


def photo_features(df):
    C = {c: load_tok(c) for c in ["img", "flip", "blank", "shuf", "capT", "capR", "imgR"]}
    rows = []
    for r in df[df.kind == "photo"].itertuples():
        a = {c: C[c][r.id] for c in C}
        f = {"id": r.id, "n_tok": len(a["img"])}
        f |= seq_feats(a["img"], "I") | seq_feats(a["capT"], "C")
        f |= pair_feats(a["img"], a["capR"], "IR")    # caption|image under target vs caption text under base
        f |= pair_feats(a["capT"], a["capR"], "CR")   # caption text: target vs base (LLM memorised the text)
        f |= pair_feats(a["img"], a["blank"], "IB")   # what the real image adds over a grey image
        f |= pair_feats(a["img"], a["shuf"], "IS")    # ... over an unrelated image
        f |= pair_feats(a["img"], a["capT"], "IT")    # ... over no image at all
        f |= pair_feats(a["img"], a["imgR"], "IH")    # caption|image: target vs base LLM + target connector
        f["flip_gap"] = float(a["img"][:, LP].astype(np.float32).mean() - a["flip"][:, LP].astype(np.float32).mean())
        rows.append(f)
    return pd.DataFrame(rows)


def fsd_features(df):
    """FSD: change of the per-token log-probs after the short fine-tune on known non-members.
    d = log p_before - log p_after; non-members gain more from the fine-tune, so higher d = member."""
    Tf, T = load_tok("Tf"), load_tok("T")
    imgf, img, capTf, capT = load_tok("imgf"), load_tok("img"), load_tok("capTf"), load_tok("capT")
    rows = []
    for r in df.itertuples():
        if r.kind == "text":
            f = pair_feats(T[r.id], Tf[r.id], "FT")
        else:
            f = pair_feats(img[r.id], imgf[r.id], "FI") | pair_feats(capT[r.id], capTf[r.id], "FC")
        rows.append({"id": r.id} | f)
    return pd.DataFrame(rows)


def domain_features(df, tag=""):
    """Target vs in-domain reference (base LLM LoRA-tuned on the other half of known, never on the scored record)."""
    T, D = load_tok("T"), load_tok(f"D{tag}")
    img, imgD = load_tok("img"), load_tok(f"imgD{tag}")
    rows = []
    for r in df.itertuples():
        f = pair_feats(T[r.id], D[r.id], f"TD{tag}") if r.kind == "text" else pair_feats(img[r.id], imgD[r.id], f"ID{tag}")
        rows.append({"id": r.id} | f)
    return pd.DataFrame(rows)
