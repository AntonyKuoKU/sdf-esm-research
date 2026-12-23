#!/bin/zsh
# 5-3 (d): how does the wall-position error depend on the size and on the shape of the wobble of the TRUE walls?
# Rectangle 5 x 4 m without objects, same microphones, noise draws and start values as ident_lik_lowt{,_M40}.json (+-1 cm, shape 0) and
# ident_lik_flat_M{10,40}_w1.json (no wobble).  New: +-2.5, 5, 20 mm (shape 0, i.e. the same profile scaled) and +-1 cm with shapes 1, 2.
# Shape 1 has one evaluation grid point (of 12470) on the wall, outside the FEM mesh: its two runs use --eval_margin 1e-4 (second xargs line).
# FEM truths first (one process; two runs of one room would race on the cache file), then at most five single-thread runs at a time.
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}; export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; D=5-3d_likelihood
$PY - <<'PYEOF'
import sys; sys.path.insert(0, "../../lib")
from fem_cache import get_fem_room; from rooms_real import make_rect; from scene import scene_cfgs
for amp, ws in ((0.005, 0), (0.01, 1), (0.01, 2), (0.0025, 0), (0.02, 0)):
    T = make_rect(seed=ws, amp=amp, objs=False)
    for f in (100., 200., 300., 500., 700., 1000.): get_fem_room(T["name"], T, scene_cfgs([f], M=10, src=T["src"])[0].k)
PYEOF
echo "FEM DONE $(date)"
for c in "0.005 0 a5_s0" "0.01 2 a10_s2" "0.0025 0 a2.5_s0" "0.02 0 a20_s0"; do for M in 40 10; do echo "$c $M"; done; done |
  xargs -P 5 -L 1 zsh -c '$0 '$D'/run_ident_lik.py --amp $1 --wseed $2 --M $4 --seeds 3 --tag _wob_$3_M$4 > '$D'/ident_lik_wob_$3_M$4.log 2>&1' $PY
for M in 40 10; do echo "0.01 1 a10_s1 $M"; done |
  xargs -P 2 -L 1 zsh -c '$0 '$D'/run_ident_lik.py --amp $1 --wseed $2 --M $4 --seeds 3 --eval_margin 1e-4 --tag _wob_$3_M$4 > '$D'/ident_lik_wob_$3_M$4.log 2>&1' $PY
echo "QUEUE WOBBLE AMP DONE $(date)"
