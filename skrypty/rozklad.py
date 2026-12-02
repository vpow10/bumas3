"""rozklad.py - CPU, sekunda. Podaj wyniki serwera, dostaniesz oszacowanie skladu testu i sily sygnalu portali.
Uzycie (plik 30_v22_zbiory_portale, dawniej 16): python skrypty/rozklad.py --s13 0.896 --s14 0.890 --s15 0.762 --s16 <wynik_pliku_16> [--flagged 966]
 s15 = tylko zbiory; s14 = zbiory+fora; s13 = zbiory+fora+portale; s16 = zbiory+portale (fora=0, caly budzet FP na portale)."""
import argparse, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
ap = argparse.ArgumentParser(); ap.add_argument("--s13", type=float, default=0.896); ap.add_argument("--s14", type=float, default=0.890)
ap.add_argument("--s15", type=float, default=0.762); ap.add_argument("--s16", "--s30", dest="s16", type=float, required=True); ap.add_argument("--flagged", type=int, default=966)
ap.add_argument("--prec", type=float, default=0.99, help="precyzja wykrytych zbiorow"); a = ap.parse_args()
N = a.flagged * a.prec / a.s15; B = 0.05 * (5000 - N)
tp_f = (a.s14 - a.s15) * N; tp_w13 = (a.s13 - a.s14) * N; tp_w16 = (a.s16 - a.s15) * N
print(f"N (memberow w tescie) ~ {N:.0f}, budzet FP ~ {B:.0f}")
print(f"wykryte: zbiory ~ {a.s15 * N:.0f}, fora ~ {tp_f:.0f}, portale w v22 ~ {tp_w13:.0f}, portale przy calym budzecie FP (plik 16) ~ {tp_w16:.0f}")
print("Ile memberow maja portale (M) i jaka jest ich AUC? (TPR przy FPR = B/(890-M), model binormalny)")
for auc in [0.55, 0.57, 0.60, 0.65, 0.70]:
    d = np.sqrt(2) * norm.ppf(auc)
    f = lambda M: M * norm.cdf(d + norm.ppf(min(max(B / (890 - M), 1e-9), 1 - 1e-9))) - tp_w16
    try:
        M = brentq(f, 5, 600); tpr = tp_w16 / M
        print(f"  AUC {auc:.2f}: M ~ {M:.0f} ({M / 890:.0%} portali), TPR przy {B / (890 - M):.0%} FPR = {tpr:.2f}, sufit (bez portali) {1 - M / N:.3f}")
    except ValueError:
        print(f"  AUC {auc:.2f}: brak rozwiazania")
print("Uwaga: w CV na known klasyfikator portali ma AUC ok. 0,64 - tej wartosci uzyj do odczytu liczby memberow portali.")
