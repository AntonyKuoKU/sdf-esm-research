#!/bin/zsh
# 5-4 (g) queue: a wall feature that TOUCHES a corner.  Truth: bump on the bottom wall centred 0.4 m from the corner (0, 0), half-width
# 0.4 m (so it spans 0 - 0.8 m along the wall; 28 % of its height at 10 cm from the corner, 72 % at 20 cm), height 20 cm or 10 cm.
# Model: corner gate ON (residual 0 within 10 cm of the corners, full beyond 30 cm; the setting of every run so far) or (almost) OFF
# (r_in 0, r0 0.02 m), with the unbounded output or with a_max sigmoid.  Step cap 5 mm in all runs, M = 10.
# Each job is killed after 50 min.   Run: nohup ./queue.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
$PY ../5-4e_dent_multiwall/build_fem_refs.py "0:0.4:0.4:0.20" "0:0.4:0.4:0.10" > fem_build.log 2>&1
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir . --marg 0.05"; S="--out sigmoid --a_max 0.40 --b0 -4"; NG="--r_in 0 --r0 0.02"
JOBS=()
for a in 20 10; do
  F="--feats 0:0.4:0.4:0.$a"
  JOBS+=("$R $F $S $NG --tag _sig_nogate_c$a|sig_nogate_c$a.log" "$R $F --tag _lin_gate_c$a|lin_gate_c$a.log" "$R $F $S --tag _sig_gate_c$a|sig_gate_c$a.log" "$R $F $NG --tag _lin_nogate_c$a|lin_nogate_c$a.log")
done
run_one() {
  $PY ${=1} > "$2" 2>&1 &
  local p=$!
  ( sleep 3000; kill $p 2>/dev/null && echo "[$(date +%H:%M)] TIMEOUT $2" >> queue.log ) &
  local w=$!
  wait $p; kill $w 2>/dev/null
  echo "[$(date +%H:%M)] end $2 $(grep -c 'IDENT FEAT NN DONE' "$2")" >> queue.log
}
i=1
while [ $i -le ${#JOBS[@]} ]; do
  for k in 0 1 2; do
    [ $((i+k)) -le ${#JOBS[@]} ] || continue
    j="${JOBS[$((i+k))]}"; cmd="${j%%|*}"; lg="${j##*|}"; echo "[$(date +%H:%M)] start $lg" >> queue.log; run_one "$cmd" "$lg" & sleep 2
  done
  wait; i=$((i+3))
done
echo "[$(date +%H:%M)] QUEUE DONE" >> queue.log
