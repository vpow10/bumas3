"""merge_kolega.py - usrednia RANGI naszego rankingu z rankingiem kolegi w grupach fora i portale (web photo).
Wartosci wyniku zostaja nasze (zbiory/fotografowie nietkniete), zmienia sie tylko kolejnosc rekordow w grupie:
rekord o sredniej randze r dostaje wartosc, ktora w naszym rankingu mial rekord o randze r. Tak powstal plik 44 (0,910).
Uzycie: python atak/merge_kolega.py --ours atak/sub_v26b_sets.csv --kolega kolega/bumas3/submissions/v4_domain_ref_4fold.csv --out X.csv [--w 0.5]"""
import argparse, json
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--ours"); ap.add_argument("--kolega"); ap.add_argument("--out")
ap.add_argument("--w", type=float, default=0.5, help="waga naszego rankingu (kolega 1-w)")
ap.add_argument("--groups", nargs="*", default=["forum post", "web photo"]); a = ap.parse_args()
typ = pd.DataFrame([json.loads(l) for l in open("test.jsonl")])[["id", "source_type"]]
o = pd.read_csv(a.ours).merge(typ, on="id"); k = pd.read_csv(a.kolega).rename(columns={"score": "k"}); o = o.merge(k, on="id")
assert len(o) == 5000, len(o)
new = o.score.values.copy()
for g in a.groups:
    ix = np.where(o.source_type.values == g)[0]
    ro = pd.Series(o.score.values[ix]).rank(ascending=False, method="average").values
    rk = pd.Series(o.k.values[ix]).rank(ascending=False, method="average").values
    print(f"{g:12s} n={len(ix)}  korelacja rang nasz-kolega (Spearman) = {np.corrcoef(ro, rk)[0, 1]:.3f}")
    r = a.w * ro + (1 - a.w) * rk
    vals = np.sort(o.score.values[ix])[::-1]                       # nasze wartosci malejaco
    order = pd.Series(r).rank(method="first").values.astype(int) - 1   # miejsce w nowym rankingu
    new[ix] = vals[order]
o["score"] = new; o[["id", "score"]].to_csv(a.out, index=False); print("zapisano", a.out, len(o))
