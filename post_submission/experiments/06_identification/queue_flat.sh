#!/bin/zsh
# 5-3 (d) with a TRUE room without wall wobble (--amp 0): is the wobble the reason why the 2-D identification stays at 3-5 x the Cramer-Rao bound?
# Same microphones, noise draws and start values as ident_lik_lowt{,_M40}{,_bc10}.json.  FEM truths first, then four lanes (3 trials each).
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}; export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2; D=5-3d_likelihood
$PY 5-5_crb/run_crb.py > 5-5_crb/crb_lik.log 2>&1 &
$PY - <<'PYEOF'
import sys; sys.path.insert(0, "../../lib")
from fem_cache import get_fem_room; from rooms_real import make_rect; from scene import scene_cfgs
T = make_rect(amp=0.0, objs=False)
for f in (100., 200., 300., 500., 700., 1000.): get_fem_room(T["name"], T, scene_cfgs([f], M=10, src=T["src"])[0].k)
PYEOF
for M in 10 40; do for w in 1 10; do
  $PY $D/run_ident_lik.py --amp 0 --M $M --seeds 3 --w_bc $w --tag _flat_M${M}_w$w > $D/ident_lik_flat_M${M}_w$w.log 2>&1 &
done; done
wait; echo "QUEUE FLAT DONE $(date)"
