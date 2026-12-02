"""set_detect.py - detektor UZYTEGO ZBIORU w tescie (pisarze, grupy, podcasty, fotografowie).
Odkrycie (29.11): w known uzyty zbior ma 6/14 memberow, ale w TESCIE wszystkie rekordy uzytego zbioru sa memberami
(rozklad cz rekordow w uzytych zbiorach testu = rozklad memberow z known; przy 6/14 bylby max ok. 0,42 powyzej progu).
Zatem dla zbiorow zadanie to wykrycie uzytego zbioru (ok. 20 z 60 na typ), a nie wybor 6 z 14.
Kroki: (1) wynik rekordu z = LR (balanced) na cechach cz_ z known, (2) statystyka zbioru = srednia z po rekordach testu,
(3) mieszanina 2 gaussow na zbiorach testu daje P(zbior uzyty), (4) wynik rekordu = P(zbior) + drobny dodatek z z.
Uzycie (z p3_student): python atak/set_detect.py [--base atak/sub_v21_prior.csv] [--out atak/sub_v22_sets.csv]"""
import argparse, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ap = argparse.ArgumentParser(); ap.add_argument("--D", default="atak/D_v13.pkl"); ap.add_argument("--base", default="atak/sub_v21_prior.csv")
ap.add_argument("--out", default="atak/sub_v22_sets.csv"); ap.add_argument("--used-frac", type=float, default=1 / 3); a = ap.parse_args()
D = pd.read_pickle(a.D); base = pd.read_csv(a.base).set_index("id").score
TXT = ["cz_BRA_mean", "cz_BRA_clip", "cz_BRA_hard", "cz_BR_mean", "cz_BRA2_mean"]
PHO = ["cz_IB_rimg_mean", "cz_IRA_mean", "cz_IQ_mean", "cz_IR_mean", "cz_IRA_clip", "cz_TRA_mean"]
GR = {"writer": TXT, "research group": TXT, "podcast": TXT, "photographer": PHO}
out = base.copy().astype(float)
for ty, cols in GR.items():
    cols = [c for c in cols if c in D and D.loc[D.type == ty, c].notna().all()]
    d = D[D.type == ty]; kn, te = d[d.split == "known"], d[d.split == "test"].copy()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)).fit(kn[cols].values, kn.member.values.astype(int))
    te["z"] = m.decision_function(te[cols].values)
    S = te.groupby("source").z.mean(); n = te.groupby("source").size()
    if ty == "photographer":  # styl zbioru: src_all_* (srednia po WSZYSTKICH rekordach zrodla), AUC 1,00 na znanych zbiorach
        sc = ["src_all_TR_mean", "src_all_TRA_mean", "src_all_TR_hard", "src_all_TRA_hard"]
        G = te.groupby("source")[sc].first(); S = ((G - G.mean()) / G.std()).mean(axis=1)
    x = S.values.reshape(-1, 1); order = np.argsort(x[:, 0])
    k = int(round(len(x) * a.used_frac))
    init = np.array([[x[order[:len(x) - k]].mean()], [x[order[len(x) - k:]].mean()]])
    gm = GaussianMixture(2, covariance_type="tied", means_init=init, weights_init=[1 - a.used_frac, a.used_frac], random_state=0, max_iter=500).fit(x)
    print("   posortowane S:", np.sort(S.values)[::-1].round(1).tolist())
    hi = int(np.argmax(gm.means_[:, 0])); P = pd.Series(gm.predict_proba(x)[:, hi], index=S.index)
    print(f"{ty:15s} zbiorow {len(S)}, rekordow/zbior {n.median():.0f}: P>0,5: {(P > .5).sum()}, P>0,9: {(P > .9).sum()}, 0,1<P<0,9: {((P > .1) & (P < .9)).sum()}, "
          f"srednie komponentow {gm.means_[:, 0].round(2)}, sd {np.sqrt(np.ravel(gm.covariances_)[0]).round(2)}, wagi {gm.weights_.round(2)}")
    if ty != "photographer":  # zbiory tekstow: wyrazna przerwa w posortowanych S -> twardy podzial po najwiekszej przerwie
        xs = np.sort(S.values)[::-1]; lo, hi_ = 8, min(len(xs) - 1, 30)
        g = int(np.argmax(xs[lo - 1:hi_ - 1] - xs[lo:hi_])) + lo; thr = (xs[g - 1] + xs[g]) / 2
        P = pd.Series(np.where(S.values > thr, 0.995, 0.005), index=S.index)
        print(f"   {ty}: przerwa po {g} zbiorach (prog {thr:.2f}), uzytych {int((P > .5).sum())}")
    zr = te.z.rank(pct=True).values
    out.loc[te.id.values] = te.source.map(P).values + 1e-3 * zr
out.reset_index().rename(columns={"index": "id"}).to_csv(a.out, index=False); print("zapisano", a.out)
