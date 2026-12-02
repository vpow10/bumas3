#!/bin/bash
# K=8: referencja z domeny na 8 foldach (kazdy model widzi 87,5% known; test = srednia z 3 modeli) -> attack2 v26 (v13 + RK4 + RK8)
# -> prior_shift -> set_detect. Powod: usrednienie forow z rankingiem kolegi (K=4, 4 foldy) dalo +0,009, wiec fora NIE sa nasycone.
# Uruchom z p3_student (tylko raz):  nohup bash atak/kolejka_k8.sh > atak/k8_log.txt 2>&1 &     Ok. 7 h GPU. Przerwanie bezpieczne (kfold_ref wznawia).
source ~/p3env/bin/activate
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
krok() { echo; echo "=================== $(date '+%H:%M:%S')  $1 ==================="; shift; "$@"; rc=$?; echo ">>> koniec (kod $rc) o $(date '+%H:%M:%S')"; return $rc; }
sleep 30
while pgrep -f "kolejka_(rano|rk|format|wznow|k4|k4b|recall|compass)\.sh" >/dev/null; do sleep 60; done
echo "start $(date '+%H:%M:%S')"
krok "referencja K=8" python atak/kfold_ref.py --data . --k 8 --test-models 3 --name-text RK8 --name-img B_rimgK8 || exit 1
[ -f atak/feats_rk8.pkl ] || { echo "BRAK atak/feats_rk8.pkl"; ls atak/feats_rk*; exit 1; }
krok "attack2 v26 = cechy v13 + RK4 + RK8" python atak/attack2.py --data . --feats atak/feats_R.pkl \
  --extra atak/feats_r2.pkl atak/feats_ra.pkl atak/feats_all2.pkl atak/feats_rimg.pkl atak/feats_rk4.pkl atak/feats_rk8.pkl \
  --out atak/sub_v26_k8.csv --repeats 3 --save-feats atak/D_v26.pkl || exit 1
krok "prior_shift (portale 0,10)" python atak/prior_shift_s.py --D atak/D_v26.pkl --portal-prior 0.10 --out atak/sub_v26b_prior.csv || exit 1
krok "set_detect" python atak/set_detect.py --D atak/D_v26.pkl --base atak/sub_v26b_prior.csv --out atak/sub_v26b_sets.csv || exit 1
echo "KOLEJKA K8 SKONCZONA $(date '+%H:%M:%S')"
