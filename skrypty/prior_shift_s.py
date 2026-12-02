"""prior_shift.py - korekta priorow grup w tescie (label shift, Saerens 2002) + portale wyzerowane.
Kalibracja izotoniczna zna udzial memberow z known (fora 19%, zbiory 12%, fotografowie 12%). Testy grup na serwerze
pokazaly, ze w tescie jest inaczej (fora ok. 13%, zbiory ok. 33%, fotografowie ok. 20%, portale ok. 9%), wiec P(member)
trzeba przeskalowac w kazdej grupie: odds_test = odds_known * (pi_test/(1-pi_test)) / (pi_known/(1-pi_known)).
pi_test szacuje EM z samych wynikow testu (dla grup z silnym sygnalem: fora, zbiory, fotografowie).
Uzycie (z p3_student): python atak/prior_shift.py [--D atak/D_v13.pkl] [--out atak/sub_v21_prior.csv]"""
import argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--D", default="atak/D_v13.pkl"); ap.add_argument("--out", default="atak/sub_v21_prior.csv")
ap.add_argument("--portal-prior", type=float, default=0.0, help="0 = portale dostaja wynik 0; inaczej stały prior portali"); a = ap.parse_args()
D = pd.read_pickle(a.D)
GR = {"forum post": ["forum post"], "zbiory": ["writer", "research group", "podcast"], "fotografowie": ["photographer"], "web photo": ["web photo"]}
te = D[D.split == "test"].copy(); te["adj"] = 0.0
for g, ts in GR.items():
    kn = D[(D.split == "known") & D.type.isin(ts)]; t = te[te.type.isin(ts)]
    pi0 = kn.member.mean(); p = np.clip(t.pred.values, 1e-4, 1 - 1e-4); o0 = pi0 / (1 - pi0)
    if g == "web photo":
        if a.portal_prior <= 0: print("web photo: wynik 0"); continue
        pi = a.portal_prior
    else:
        pi = pi0
        for _ in range(500):
            odds = p / (1 - p) * (pi / (1 - pi)) / o0; q = odds / (1 + odds); pn = q.mean()
            if abs(pn - pi) < 1e-7: break
            pi = pn
    odds = p / (1 - p) * (pi / (1 - pi)) / o0; te.loc[t.index, "adj"] = odds / (1 + odds)
    print(f"{g:13s} prior known {pi0:.3f} -> test {pi:.3f} (ok. {pi * len(t):.0f} memberow z {len(t)})")
te[["id"]].assign(score=te.adj.values).to_csv(a.out, index=False); print("zapisano", a.out)
old = te.pred.values; adj = te.adj.values; nz = te.type.values != "web photo"
r = lambda x: pd.Series(x).rank(ascending=False).values
top = 1200  # ile rekordow wchodzi do gornej czesci rankingu
for nm, sc in [("v15 bez portali (0,851)", np.where(nz, old, 0)), ("v21 prior", adj)]:
    o = np.argsort(-sc)[:top]; print(nm, "w gornych", top, ":", pd.Series(te.type.values[o]).value_counts().to_dict())
