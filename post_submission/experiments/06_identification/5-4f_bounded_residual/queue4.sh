#!/bin/zsh
# 5-4 (f) queue 4: probe for the corner dead zone.  All runs so far kept the corner gate (residual exactly 0 within 10 cm of the
# corners, 1 beyond 30 cm).  Question: does the identification survive when the gate is (almost) removed, with the a_max sigmoid
# output or with the unbounded output?  Truth: the 30 cm bump in the middle of the bottom wall (no feature near a corner yet), M = 10.
#   nogate : r_in 0, r0 0.02 m  (residual free everywhere except the corner point itself)
#   gate7  : r_in 0.07, r0 0.15 m  (smallest dead zone that still covers the 3-6 cm windows of the sampler's corner snap)
# Each job is killed after 50 min.   Run: nohup ./queue4.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir . --feats 0:2.6:0.5:0.30"; S="--out sigmoid --a_max 0.40 --b0 -4"
JOBS=(
 "$R $S --r_in 0 --r0 0.02 --tag _sig_cap_a30_nogate|sig_cap_a30_nogate.log"
 "$R --r_in 0 --r0 0.02 --tag _lin_cap_a30_nogate|lin_cap_a30_nogate.log"
 "$R --r_in 0.07 --r0 0.15 --tag _lin_cap_a30_gate7|lin_cap_a30_gate7.log"
)
run_one() {
  $PY ${=1} > "$2" 2>&1 &
  local p=$!
  ( sleep 3000; kill $p 2>/dev/null && echo "[$(date +%H:%M)] TIMEOUT $2" >> queue4.log ) &
  local w=$!
  wait $p; kill $w 2>/dev/null
  echo "[$(date +%H:%M)] end $2 $(grep -c 'IDENT FEAT NN DONE' "$2")" >> queue4.log
}
for j in "${JOBS[@]}"; do
  cmd="${j%%|*}"; lg="${j##*|}"; echo "[$(date +%H:%M)] start $lg" >> queue4.log; run_one "$cmd" "$lg" & sleep 2
done
wait; echo "[$(date +%H:%M)] QUEUE DONE" >> queue4.log
