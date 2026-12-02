"""forum_quota.py - ustawia, ile postow forum jest w gornych N miejscach rankingu (reszta miejsc dla portali itd.).
Kolejnosc WEWNATRZ kazdej grupy zostaje bez zmian; do wynikow forow dodajemy stala c (szukana bisekcja),
tak zeby w gornych --n rekordach bylo --target postow forum.
Uzycie: python atak/forum_quota.py --inp X.csv --target 231 --n 1340 --out Y.csv"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--inp"); ap.add_argument("--out"); ap.add_argument("--target", type=int); ap.add_argument("--n", type=int, default=1340)
ap.add_argument("--group", default="forum post")
a = ap.parse_args()
t = {json.loads(l)["id"]: json.loads(l)["source_type"] for l in open("test.jsonl")}
d = pd.read_csv(a.inp); g = (d.id.map(t) == a.group).values; s = d.score.values.astype(float)


def cnt(c):
    x = s + c * g
    top = np.argsort(-x, kind="stable")[: a.n]
    return g[top].sum()


lo, hi = -2.0, 2.0
assert cnt(lo) <= a.target <= cnt(hi), (cnt(lo), cnt(hi))
for _ in range(60):
    mid = (lo + hi) / 2
    if cnt(mid) < a.target: lo = mid
    else: hi = mid
c = hi
d["score"] = s + c * g
d["score"] = d.score.rank(method="first") / len(d)  # tylko kolejnosc, wartosci 0..1
print(f"c = {c:.4f}, forow w gornych {a.n}: {cnt(c)} (przed: {cnt(0)})")
d[["id", "score"]].to_csv(a.out, index=False); print("zapisano", a.out)
