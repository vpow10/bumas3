#!/bin/bash
# NOC 30.11/1.12: drugi niezalezny K=8 (inny podzial na foldy i ziarno, seed=1) -> srednia z pierwszym K8 i K4 -> attack2 v28 -> prior -> sets -> merge z kolega.
# Zysk spodziewany maly (+0,002..0,005): mniej szumu referencji. Ok. 7 h GPU. Przerwanie bezpieczne (kfold_ref wznawia).
#   nohup bash atak/kolejka_nocna2.sh > atak/nocna2_log.txt 2>&1 &
source ~/p3env/bin/activate
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
OUTD="$HOME/BUMAS3/do_wyslania"
krok() { echo; echo "=================== $(date '+%H:%M:%S')  $1 ==================="; shift; "$@"; rc=$?; echo ">>> koniec (kod $rc) o $(date '+%H:%M:%S')"; return $rc; }
while pgrep -f "kolejka_k8\.sh" >/dev/null; do sleep 60; done
[ -f atak/feats_rk8.pkl ] || { echo "brak feats_rk8.pkl - K8 sie nie udalo, koncze"; exit 1; }
krok "K=8 seed 1" python atak/kfold_ref.py --data . --k 8 --seed 1 --tag s1 --test-models 3 --name-text RK8s1 --name-img B_rimgK8s1 || exit 1
[ -f atak/feats_rk8s1.pkl ] || { echo "BRAK atak/feats_rk8s1.pkl"; exit 1; }
krok "attack2 v28 = v13 + RK4 + RK8 + RK8s1" python atak/attack2.py --data . --feats atak/feats_R.pkl \
  --extra atak/feats_r2.pkl atak/feats_ra.pkl atak/feats_all2.pkl atak/feats_rimg.pkl atak/feats_rk4.pkl atak/feats_rk8.pkl atak/feats_rk8s1.pkl \
  --out atak/sub_v28.csv --repeats 3 --save-feats atak/D_v28.pkl || exit 1
krok "prior_shift v28 (portale 0,10)" python atak/prior_shift_s.py --D atak/D_v28.pkl --portal-prior 0.10 --out atak/sub_v28b_prior.csv || exit 1
krok "set_detect v28" python atak/set_detect.py --D atak/D_v28.pkl --base atak/sub_v28b_prior.csv --out atak/sub_v28b_sets.csv || exit 1
krok "60: v28 + kolega" python atak/merge_kolega.py --ours atak/sub_v28b_sets.csv \
  --kolega kolega/bumas3/submissions/v4_domain_ref_4fold.csv --out "$OUTD/60_D_v28_k8x2_kolega.csv" || exit 1
cat >> "$OUTD/OPISY.txt" <<'TXT'

60_D_v28_k8x2_kolega.csv
Same as file 50 but features also use a second independent 8 fold reference model (other fold split and seed); forum and web photo order averaged with colleague v4.
TXT
echo "KOLEJKA NOCNA2 SKONCZONA $(date '+%H:%M:%S')"
