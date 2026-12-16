#!/bin/zsh
# 5-4 (h) queue.  (A) Two-sided bounded output WITHOUT the corner gate: can one setting identify bumps AND dents, near a corner and in the
# middle of a wall?  5-4 (g) showed that the one-sided sigmoid (0 ... +40 cm) lets the gate go, but it cannot represent dents.
#   outputs: sigmoid2 = one shifted sigmoid, -20 ... +40 cm, psi = 0 at the start
#            dsig     = bump channel minus dent channel (two one-sided sigmoids), -20 ... +40 cm
#   truths (bottom wall): corner bump 20 cm (centre 0.4 m from the corner, half-width 0.4 m), centre bump 30 cm, centre dent 10 cm,
#            corner dent 10 cm (new).  References missing so far: unbounded output with / without gate on the corner dent, without gate on
#            the centre dent.
# (B) Seeds 1 and 2 of the headline comparison of 5-4 (g) (corner bump 20 cm: unbounded + gate vs one-sided sigmoid + no gate).  The seed
#     changes the wall wobble of the truth, the microphones, the noise, the start and the network initialisation.
# Gate OFF = r_in 0, r0 0.02 m.  Step cap 5 mm and M = 10 in all runs.  Each job is killed after 50 min.
# Run: nohup ./queue.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
[ "$1" = "--list" ] || $PY ../5-4e_dent_multiwall/build_fem_refs.py "0:0.4:0.4:-0.10" --seed=1 "0:0.4:0.4:0.20" --seed=2 "0:0.4:0.4:0.20" > fem_build.log 2>&1
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir . --marg 0.05"; NG="--r_in 0 --r0 0.02"
S1="--out sigmoid --a_max 0.40 --b0 -4"; S2="--out sigmoid2 --a_max 0.40 --a_min 0.20"; DS="--out dsig --a_max 0.40 --a_min 0.20 --b0 -4"
typeset -A TR; TR=(c20 "0:0.4:0.4:0.20" a30 "0:2.6:0.5:0.30" dent10 "0:2.6:0.5:-0.10" cdent10 "0:0.4:0.4:-0.10")
JOBS=()
for t in cdent10 c20 dent10 a30; do
  F="--feats ${TR[$t]}"
  JOBS+=("$R $F $S2 $NG --tag _sig2_nogate_$t|sig2_nogate_$t.log" "$R $F $DS $NG --tag _dsig_nogate_$t|dsig_nogate_$t.log")
  [ $t = cdent10 ] && JOBS+=("$R $F --tag _lin_gate_$t|lin_gate_$t.log" "$R $F $NG --tag _lin_nogate_$t|lin_nogate_$t.log")
  [ $t = dent10 ] && JOBS+=("$R $F $NG --tag _lin_nogate_$t|lin_nogate_$t.log")
done
for s in 1 2; do
  F="--feats ${TR[c20]} --seed $s"
  JOBS+=("$R $F --tag _lin_gate_c20_s$s|lin_gate_c20_s$s.log" "$R $F $S1 $NG --tag _sig_nogate_c20_s$s|sig_nogate_c20_s$s.log")
done
run_one() {
  $PY ${=1} > "$2" 2>&1 &
  local p=$!
  ( sleep 3000; kill $p 2>/dev/null && echo "[$(date +%H:%M)] TIMEOUT $2" >> queue.log ) &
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
echo "[$(date +%H:%M)] QUEUE DONE" >> queue.log
