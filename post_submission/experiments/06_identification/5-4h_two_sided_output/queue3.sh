#!/bin/zsh
# 5-4 (h) queue 3: trials 2 and 3 (seeds 2, 3) of the remaining three truths, so that the comparison "unbounded output + corner gate" vs
# "two-sided bounded output (dsig), no gate" rests on three trials for all four truths (the corner bump 20 cm already has seeds 0, 2, 3).
#   truths (bottom wall): centre bump 30 cm, centre dent 10 cm, corner dent 10 cm.  The seed changes the wall wobble of the truth, the
#   microphones, the noise, the start and the network initialisation.  M = 10, step cap 5 mm, gate OFF = r_in 0, r0 0.02 m.
# Seed 1 is skipped as in queue2.sh (set-up failure of the evaluation grid for that wobble).  Each job is killed after 60 min.
# Run: nohup ./queue3.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=../../../../.venv/bin/python; export OMP_NUM_THREADS=3
typeset -A TR; TR=(a30 "0:2.6:0.5:0.30" dent10 "0:2.6:0.5:-0.10" cdent10 "0:0.4:0.4:-0.10")
[ "$1" = "--list" ] || $PY ../5-4e_dent_multiwall/build_fem_refs.py --seed=2 ${TR[a30]} ${TR[dent10]} ${TR[cdent10]} --seed=3 ${TR[a30]} ${TR[dent10]} ${TR[cdent10]} > fem_build3.log 2>&1
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir . --marg 0.05"; NG="--r_in 0 --r0 0.02"; DS="--out dsig --a_max 0.40 --a_min 0.20 --b0 -4"
JOBS=()
for s in 2 3; do for t in a30 dent10 cdent10; do
  F="--feats ${TR[$t]} --seed $s"
  JOBS+=("$R $F --tag _lin_gate_${t}_s$s|lin_gate_${t}_s$s.log" "$R $F $DS $NG --tag _dsig_nogate_${t}_s$s|dsig_nogate_${t}_s$s.log")
done; done
run_one() {
  $PY ${=1} > "$2" 2>&1 &
  local p=$!
  ( sleep 3600; kill $p 2>/dev/null && echo "[$(date +%H:%M)] TIMEOUT $2" >> queue.log ) &
  local w=$!
  wait $p; kill $w 2>/dev/null
  echo "[$(date +%H:%M)] end $2 $(grep -c 'IDENT FEAT NN DONE' "$2")" >> queue.log
}
if [ "$1" = "--list" ]; then for j in $JOBS; do echo "$j"; done; exit; fi
i=1
while [ $i -le ${#JOBS[@]} ]; do
  for k in 0 1 2; do
    [ $((i+k)) -le ${#JOBS[@]} ] || continue
    j="${JOBS[$((i+k))]}"; cmd="${j%%|*}"; lg="${j##*|}"; echo "[$(date +%H:%M)] start $lg" >> queue.log; run_one "$cmd" "$lg" & sleep 2
  done
  wait; i=$((i+3))
done
echo "[$(date +%H:%M)] QUEUE3 DONE" >> queue.log
