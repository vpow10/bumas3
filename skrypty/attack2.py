"""
attack2.py - ulepszony klasyfikator (CPU, kilka minut). Czyta feats.pkl (z extract.py) i ewentualnie feats_*.pkl.

Co dodaje wzgledem attack.py:
  * KALIBRACJA W OBREBIE ZBIORU: w known kazdy zbior (pisarz, grupa, podcast, fotograf) ma 5-14 rekordow
    na pewno NIE uzytych (member=0). To idealny punkt odniesienia "jak BUMAS reaguje na teksty tego autora,
    ktorych nie widzial". Kazdy rekord porownujemy z nimi: z = (x - srednia_nonmember) / odch_std.
    (pomysl z Maini i in., LLM Dataset Inference: opublikowana vs nieopublikowana czesc zbioru)
  * CECHY ZBIORU: o ile srednia rekordow zbioru (w tym samym pliku) odstaje od jego non-memberow
    -> czy zbior w ogole byl uzyty.
  * Jeden ranking dla wszystkich typow: P(member) skalibrowane (izotonicznie) w kazdej grupie.

Uzycie:  python atak/attack2.py --data . [--out atak/sub_v2.csv] [--extra atak/feats_x.pkl ...]
"""
import argparse
import json
import os
import pickle
import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--feats", default=None)
ap.add_argument("--scal", nargs="*", default=[], help="pliki CSV (id + kolumny) ze skalarnymi cechami, np. sondy")
ap.add_argument("--extra", nargs="*", default=[], help="dodatkowe pliki z cechami (slowniki (id, nazwa) -> tablica)")
ap.add_argument("--out", default=None)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--save-feats", default=None, help="zapisz tabele cech (parquet/csv)")
args = ap.parse_args()
DATA = os.path.abspath(args.data)
FEATS = args.feats or os.path.join(DATA, "atak", "feats.pkl")
OUT = args.out or os.path.join(DATA, "atak", "sub_v2.csv")


def tpr_przy_5_fpr(wyniki, etykiety):  # dokladnie jak na serwerze
    pary = sorted(zip([float(w) for w in wyniki], [int(e) for e in etykiety]), key=lambda p: -p[0])
    P = sum(e for _, e in pary); N = len(pary) - P
    tp = fp = 0; best = 0.0; i = 0
    while i < len(pary):
        j = i
        while j < len(pary) and pary[j][0] == pary[i][0]:
            j += 1
        tp += sum(e for _, e in pary[i:j]); fp += sum(1 - e for _, e in pary[i:j])
        if fp / N > 0.05:
            break
        best = tp / P
        i = j
    return best


# ---------------- dane ----------------
recs = []
for f, split in [("known.jsonl", "known"), ("test.jsonl", "test")]:
    with open(os.path.join(DATA, f), encoding="utf-8") as fh:
        for l in fh:
            r = json.loads(l); r["split"] = split; recs.append(r)
F = pickle.load(open(FEATS, "rb"))
for e in args.extra:
    F.update(pickle.load(open(e, "rb")))
names = {k[1] for k in F}
print("warianty w cechach:", sorted(names))


def low(x, q=0.2):
    k = max(1, int(len(x) * q)); return float(np.sort(x)[:k].mean())


def high(x, q=0.2):
    k = max(1, int(len(x) * q)); return float(np.sort(x)[-k:].mean())


def one(a, p):
    lp, mu, sd = a[0], a[1], a[2]
    z = (lp - mu) / sd
    return {p + "loss": float(-lp.mean()), p + "mink20": low(lp), p + "minkpp20": low(z), p + "minkpp": float(z.mean())}


def two(a, b, p):
    n = min(a.shape[1], b.shape[1]); a, b = a[:, -n:], b[:, -n:]
    d = a[0] - b[0]
    dz = (a[0] - a[1]) / a[2] - (b[0] - b[1]) / b[2]
    # tokeny "trudne" dla modelu odniesienia (rzadkie nazwy itp.) - tam zapamietanie widac najmocniej
    hard = b[0] < np.quantile(b[0], 0.7) if n >= 5 else np.ones(n, bool)
    return {p + "mean": float(d.mean()), p + "median": float(np.median(d)), p + "top20": high(d),
            p + "top5": high(d, 0.05), p + "low20": low(d), p + "std": float(d.std()), p + "pos": float((d > 0).mean()),
            p + "hard": float(d[hard].mean()), p + "z_mean": float(dz.mean()), p + "z_top20": high(dz),
            p + "clip": float(np.clip(d, -2, 2).mean())}


rows = []
for r in recs:
    rid = r["id"]
    f = {"id": rid, "split": r["split"], "member": r.get("member", -1), "source": r["source"], "type": r["source_type"]}
    if r["kind"] == "text":
        if (rid, "B") not in F or (rid, "Q") not in F:
            continue
        B, Q = F[(rid, "B")], F[(rid, "Q")]
        f.update(one(B, "B_")); f.update(one(Q, "Q_")); f.update(two(B, Q, "BQ_"))
        for v in sorted(names - {"B", "Q"}):
            if (rid, v) in F and not v.endswith("_txt") and not v.startswith("B_"):
                f.update(one(F[(rid, v)], v + "_")); f.update(two(B, F[(rid, v)], "B" + v + "_"))
        f["n"] = B.shape[1]
        zl = len(zlib.compress(r["text"].encode("utf-8")))
        f["zlibB"] = f["B_loss"] * f["n"] / zl
    else:
        ks = ["B_img", "B_shuf", "B_noise", "B_txt", "Q_txt"]
        if any((rid, k) not in F for k in ks):
            continue
        I, S, N, T, Q = (F[(rid, k)] for k in ks)
        for a, p in [(I, "I_"), (S, "S_"), (N, "N_"), (T, "T_"), (Q, "Q_")]:
            f.update(one(a, p))
        f.update(two(I, Q, "IQ_")); f.update(two(I, S, "IS_")); f.update(two(I, N, "IN_"))
        f.update(two(T, Q, "TQ_")); f.update(two(I, T, "IT_"))
        for v in sorted(names):
            if v.endswith("_txt") and v not in ("B_txt", "Q_txt") and (rid, v) in F:
                Rr = F[(rid, v)]; vv = v[:-4]
                f.update(one(Rr, vv + "t_")); f.update(two(I, Rr, "I" + vv + "_")); f.update(two(T, Rr, "T" + vv + "_"))
            if v.startswith("B_") and v not in ks and (rid, v) in F:  # dodatkowe warianty zdjec
                f.update(two(I, F[(rid, v)], "I" + v + "_"))
        f["n"] = I.shape[1]
    rows.append(f)
D = pd.DataFrame(rows)
for sc in args.scal:  # skalarne cechy z zewnatrz (np. sondy z probe_train.py)
    D = D.merge(pd.read_csv(sc), on="id", how="left")
print(f"rekordow z cechami: {len(D)}  (known {(D.split == 'known').sum()}, test {(D.split == 'test').sum()})")
base_cols = [c for c in D.columns if c not in {"id", "split", "member", "source", "type"}]

# ---------------- kalibracja w obrebie zbioru ----------------
# Dla rekordu x ze zbioru s: punkt odniesienia = rekordy known z s o member=0 (bez samego x).
# cz_ = (x - srednia_ref) / odch_ref.  Cechy zbioru set_* = statystyki cz_ wszystkich rekordow s w tym samym
# pliku (known albo test) - liczone tak samo dla known i test.
COLL = ["writer", "research group", "podcast", "photographer"]
coll = D["type"].isin(COLL)
SUF = ["mean", "top20", "hard", "z_mean", "median", "clip", "top5"]
PAIR = ("BQ_", "IQ_", "IS_", "IN_", "TQ_", "IT_", "BR", "IR", "TR", "BFB_", "IB_", "FB_", "B_fsd_")
KEY_ALL = [c for c in base_cols if c.startswith(PAIR) and c.endswith(tuple("_" + x for x in SUF))] + \
          ["B_loss", "I_loss", "B_minkpp", "I_minkpp", "T_loss", "BQ_low20", "BFB_low20"]
KEY_ALL = [c for c in KEY_ALL if c in D]
new = {}
Dc = D[coll]
for src, g in Dc.groupby("source"):
    KEY = [c for c in KEY_ALL if g[c].notna().all()]
    isref = ((g["split"] == "known") & (g["member"] == 0)).values
    for c in KEY:
        x = g[c].values.astype(float)
        rv = x[isref]
        s1, s2, n0 = rv.sum(), (rv ** 2).sum(), len(rv)
        s = np.where(isref, s1 - x, s1); q = np.where(isref, s2 - x * x, s2); n = np.where(isref, n0 - 1, n0)
        mu = s / np.maximum(n, 1)
        sd = np.sqrt(np.maximum(q / np.maximum(n, 1) - mu ** 2, 0)) + 1e-3
        cz = (x - mu) / sd
        new.setdefault("cz_" + c, {}).update(dict(zip(g.index, cz)))
        new.setdefault("cd_" + c, {}).update(dict(zip(g.index, x - mu)))
        # cecha zbioru liczona ZAWSZE na rekordach testowych zbioru (niezalezne od ref) - ta sama wartosc dla
        # wierszy known i test tego zbioru, wiec trening i test widza identycznie liczona ceche
        gt = (g["split"] == "test").values
        z = np.sort(cz[gt])
        for nm, val in [("set_mean_", z.mean()), ("set_med_", np.median(z)), ("set_top6_", z[-6:].mean()),
                        ("set_low6_", z[:6].mean())]:
            new.setdefault(nm + c, {}).update({ix: val for ix in g.index})
        for sp in ["known", "test"]:
            gm = (g["split"] == sp).values
            if gm.any():
                r = pd.Series(cz[gm]).rank(pct=True).values
                new.setdefault("rank_" + c, {}).update(dict(zip(g.index[gm], r)))
# poziom calego zbioru (wszystkie rekordy known+test, bez etykiet): model uczy sie STYLU uzytego autora,
# wiec wszystkie jego rekordy sa "lepiej znane" niz rekordy innych autorow tego samego typu
for src, g in Dc.groupby("source"):
    for c in KEY_ALL:
        if g[c].notna().all():
            new.setdefault("src_all_" + c, {}).update({ix: g[c].mean() for ix in g.index})
for k, v in new.items():
    D[k] = pd.Series(v)
D = D.copy()
for c in KEY_ALL:  # wzgledem mediany zbiorow tego samego typu
    if "src_all_" + c in D:
        med = D[coll].groupby("type")["src_all_" + c].transform("median")
        D.loc[coll, "src_rel_" + c] = D.loc[coll, "src_all_" + c] - med
for t in COLL[:3]:
    D["is_" + t] = (D["type"] == t).astype(float)
# zbiory "kalibracyjne": w known maja same non-membery z konstrukcji (5 albo 8 rekordow) -> nie ucz na nich
nk = D[D.split == "known"].groupby("source").size()
D["calib_only"] = D["source"].map(nk).isin([5, 8]) & coll & (D.split == "known")
D["n_ref"] = D["source"].map(D[(D.split == "known") & (D.member == 0)].groupby("source").size())
print("rekordow known tylko-kalibracyjnych (nie trenujemy na nich):", int(D.calib_only.sum()))

GROUPS = {"forum post": ["forum post"], "web photo": ["web photo"],
          "zbiory tekstow": ["writer", "research group", "podcast"], "fotografowie": ["photographer"]}


def feat_cols(sub):
    bad = {"id", "split", "member", "source", "type", "calib_only", "n_ref", "oof", "pred"}
    return [c for c in sub.columns if c not in bad and sub[c].notna().all() and sub[c].std() > 0]


def models():
    return [HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=0),
            make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))]


D["oof"] = np.nan; D["pred"] = np.nan
rep = []
for gname, types in GROUPS.items():
    sub = D[D["type"].isin(types)]
    kn, te = sub[sub.split == "known"], sub[sub.split == "test"]
    if len(kn) == 0 or kn.member.sum() < 5:
        continue
    cols = feat_cols(kn)
    X, y = kn[cols].values, kn.member.values
    calib = kn.calib_only.values.astype(bool)
    # zbiory: foldy po source, zeby rekordy jednego autora nie byly i w treningu, i w walidacji
    grp = kn.source.values
    oof = np.zeros(len(kn)); oof_m = np.zeros((2, len(kn)))
    for r_ in range(args.repeats):
        if gname in ("zbiory tekstow", "fotografowie"):
            u = np.unique(grp); rng = np.random.RandomState(r_); perm = dict(zip(u, rng.permutation(len(u)) % 5))
            folds = [(np.where(np.vectorize(perm.get)(grp) != f)[0], np.where(np.vectorize(perm.get)(grp) == f)[0]) for f in range(5)]
        else:
            folds = list(StratifiedKFold(5, shuffle=True, random_state=r_).split(X, y))
        for tr, va in folds:
            tr = tr[~calib[tr]]
            for mi, m in enumerate(models()):
                m.fit(X[tr], y[tr])
                p = m.predict_proba(X[va])[:, 1]
                oof_m[mi, va] += p / args.repeats
    srt = [np.sort(oof_m[i]) for i in range(2)]
    q = lambda i, v: np.searchsorted(srt[i], v, side="right") / len(srt[i])
    oof = q(0, oof_m[0]) + q(1, oof_m[1])
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    D.loc[kn.index, "oof"] = iso.predict(oof) + 1e-6 * oof
    if len(te):
        ps = []
        for m in models():
            m.fit(X[~calib], y[~calib]); ps.append(m.predict_proba(te[cols].values)[:, 1])
        # te same rangi co w OOF: pozycja wzgledem rozkladu OOF kazdego modelu
        pr = q(0, ps[0]) + q(1, ps[1])
        D.loc[te.index, "pred"] = iso.predict(pr) + 1e-6 * pr
    line = {"grupa": gname, "known": len(kn), "member": int(y.sum()), "cech": len(cols)}
    for nm, col in [("LOSS", "B_loss" if "B_loss" in kn and kn.B_loss.notna().all() else "I_loss"),
                    ("BUMAS-Qwen", "BQ_mean" if "BQ_mean" in kn and kn.BQ_mean.notna().all() else "IQ_mean")]:
        s = kn[col].values * (-1 if nm == "LOSS" else 1)
        line[nm] = tpr_przy_5_fpr(s, y)
    line["HGB"] = tpr_przy_5_fpr(oof_m[0], y); line["LR"] = tpr_przy_5_fpr(oof_m[1], y)
    line["razem"] = tpr_przy_5_fpr(oof, y)
    rep.append(line)
    # najlepsze pojedyncze cechy
    best = sorted(((max(tpr_przy_5_fpr(kn[c].values, y), tpr_przy_5_fpr(-kn[c].values, y)), c) for c in cols), reverse=True)[:6]
    print(f"[{gname}] najlepsze pojedyncze cechy: " + ", ".join(f"{c}={v:.3f}" for v, c in best))

R = pd.DataFrame(rep)
pd.set_option("display.width", 200)
print("\nTPR przy 5% FPR w kazdej grupie (walidacja krzyzowa na known):")
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
kn = D[(D.split == "known") & D.oof.notna()]
print(f"\nWYNIK LACZNY (known, jeden ranking): {tpr_przy_5_fpr(kn.oof.values, kn.member.values):.3f}")
s = kn.sort_values("oof", ascending=False)
N = (s.member == 0).sum(); top = s[((s.member == 0).cumsum() / N) <= 0.05]
for t in sorted(kn.type.unique()):
    print(f"   {t:15s}: wskazano {((top.type == t) & (top.member == 1)).sum()} z {((kn.type == t) & (kn.member == 1)).sum()}")
# przyblizenie skladu testu: w tescie zbiory maja duzo wiecej memberow (40 zbiorow/typ ma membery tylko w tescie).
# zalozenie (z cech zbiorow w tescie): ok. 20 uzytych zbiorow na typ x 6 memberow (podcast ok. 14 x 4); pojedyncze jak w known
exp_m = {"forum post": 1270 * 0.19, "web photo": 890 * 0.21, "writer": 120, "research group": 120, "photographer": 120, "podcast": 56}
exp_all = {"forum post": 1270, "web photo": 890, "writer": 840, "research group": 840, "photographer": 840, "podcast": 320}
w = np.zeros(len(kn))
for t in exp_m:
    mt = (kn.type == t).values
    nm, nn = ((kn.member == 1) & mt).sum(), ((kn.member == 0) & mt).sum()
    w[mt & (kn.member == 1).values] = exp_m[t] / max(nm, 1)
    w[mt & (kn.member == 0).values] = (exp_all[t] - exp_m[t]) / max(nn, 1)
o = np.argsort(-kn.oof.values); yy = kn.member.values[o]; ww = w[o]
fp = np.cumsum(ww * (1 - yy)) / (ww * (1 - yy)).sum(); tp = np.cumsum(ww * yy) / (ww * yy).sum()
print(f"WYNIK WAZONY skladem testu (szacunek wyniku serwera): {tp[fp <= 0.05].max():.3f}")
te = D[(D.split == "test")]
if te.pred.notna().all() and len(te) == 5000:
    te[["id"]].assign(score=te.pred.values).to_csv(OUT, index=False)
    print(f"Zapisano zgloszenie: {OUT}")
else:
    print(f"(brak pelnego testu: {te.pred.notna().sum()} z 5000 - nie zapisuje zgloszenia)")
if args.save_feats:
    D.to_pickle(args.save_feats)
