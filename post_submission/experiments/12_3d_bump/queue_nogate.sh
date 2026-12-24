#!/bin/bash
# Pilot: the main truth (bump +30 cm on the face x = 0) with the two-sided bounded output and WITHOUT the edge gate
# (--r_in 0 --r0 0.02; 3-D counterpart of 06_identification 5-4 (h) and of the rerun in 07_closed_loop, addendum 12/23).
# Everything else as in queue_feat2.sh (run G): --pe 4 --out dsig --a_min 0.40 --prior_l1 0.02 --w_bc 10.
# First a gradient check (code gradient / central difference) with and without the gate, then 40 microphones x 3 trials and 10 microphones x 3 trials.
# A lane waits until the tmux session given as $2 has ended (another queue on the same GPUs) and until its GPU is idle.
#   bash queue_nogate.sh "0 1 2 3" wobamp
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=(${1:-0 1 2 3}); AFTER=${2:-}; n=f0c2.2-1.4W0.7a+30
NG="--r_in 0 --r0 0.02"; COMMON="--device cuda --pe 4 --name $n --out dsig --a_min 0.40 --prior_l1 0.02 --w_bc 10"
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
lane() { local g=$1; shift
  while [ -n "$AFTER" ] && tmux has-session -t "$AFTER" 2>/dev/null; do sleep 120; done
  until free $g && sleep 60 && free $g; do sleep 120; done
  for r in "$@"; do IFS=: read M s <<< "$r"
    if [ $M = gc ]; then
      for v in gate nogate; do [ $v = nogate ] && x="$NG" || x=""
        CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py $COMMON --M 10 --seed 0 $x --gradcheck 1 2>&1 | grep -v -e Warn -e Consider > gradcheck_dsig_$v.log; done
      continue; fi
    out=ident_bump3d_${n}_res_M${M}_s${s}_sym_bc10_nogate.json; [ -e $out ] && continue
    echo "$(date +%H:%M) start M$M s$s on GPU $g" >> queue_nogate.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py $COMMON --M $M --seed $s $NG --tag _sym_bc10_nogate 2>&1 | grep --line-buffered -v -e Warn -e Consider > nogate_G_M${M}_res_s${s}.log
    [ -e $out ] && echo "$(date +%H:%M) done M$M s$s" >> queue_nogate.log || echo "$(date +%H:%M) FAILED M$M s$s" >> queue_nogate.log
  done; }
lane ${GPUS[0]} 40:0 10:1 & lane ${GPUS[1]} 40:1 10:2 & lane ${GPUS[2]} 40:2 & lane ${GPUS[3]} gc:0 10:0 & wait
touch NOGATE_DONE
