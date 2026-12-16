#!/bin/zsh
# 5-4 (f) queue 2: controls that separate "bounded output" from "step cap".
#   queue.sh showed that the no-cap runs are fine at 20 cm but worse than the 5-4 (d) baseline at 30 cm (and one M = 40 run diverged).
#   Here: bounded outputs WITH the 5 mm step cap, and the unbounded output WITHOUT it, on the 30 cm bump.
# Each job is killed after 50 min (a diverging run otherwise crawls for more than an hour).
# Run: nohup ./queue2.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir ."; B30="--feats 0:2.6:0.5:0.30"
T="--out tanh --a_max 0.40"; S="--out sigmoid --a_max 0.40 --b0 -4"
JOBS=(
 "$R $B30 $T --tag _tanh_cap_a30|tanh_cap_a30.log"
 "$R $B30 $S --tag _sig_cap_a30|sig_cap_a30.log"
 "$R $B30 --psi_cap 0 --tag _lin_nocap_a30|lin_nocap_a30.log"
 "$R $B30 $T --M 40 --tag _tanh_cap_a30_M40|tanh_cap_a30_M40.log"
 "$R $B30 $S --M 40 --tag _sig_cap_a30_M40|sig_cap_a30_M40.log"
 "$R $B30 --psi_cap 0 --M 40 --tag _lin_nocap_a30_M40|lin_nocap_a30_M40.log"
)
run_one() {  # $1 = command, $2 = log
  $PY ${=1} > "$2" 2>&1 &
  local p=$!
  ( sleep 3000; kill $p 2>/dev/null && echo "[$(date +%H:%M)] TIMEOUT $2" >> queue2.log ) &
  local w=$!
  wait $p; kill $w 2>/dev/null
  echo "[$(date +%H:%M)] end $2 $(grep -c 'IDENT FEAT NN DONE' "$2")" >> queue2.log
}
for i in 1 4; do   # two batches of three
  for k in 0 1 2; do
    j="${JOBS[$((i+k))]}"; cmd="${j%%|*}"; lg="${j##*|}"
    echo "[$(date +%H:%M)] start $lg" >> queue2.log
    run_one "$cmd" "$lg" &
    sleep 2
  done
  wait
done
echo "[$(date +%H:%M)] QUEUE DONE" >> queue2.log
