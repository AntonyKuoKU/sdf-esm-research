#!/bin/bash
# Control for queue_nogate.sh: the same runs WITH the edge gate (default --r_in 0.10 --r0 0.30) and the same output range -40 ... +40 cm
# (--a_min 0.40), so that gate / no gate differ in the gate only.  The run with 40 microphones, trial 0, exists already (queue_feat2.sh, run G).
#   bash queue_gate_ctrl.sh "0 1 2 3"
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=(${1:-0 1 2 3}); n=f0c2.2-1.4W0.7a+30
COMMON="--device cuda --pe 4 --name $n --out dsig --a_min 0.40 --prior_l1 0.02 --w_bc 10"
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
lane() { local g=$1; shift
  until free $g && sleep 60 && free $g; do sleep 120; done
  for r in "$@"; do IFS=: read M s <<< "$r"
    out=ident_bump3d_${n}_res_M${M}_s${s}_sym_bc10.json; [ -e $out ] && continue
    echo "$(date +%H:%M) start M$M s$s on GPU $g" >> queue_gate_ctrl.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py $COMMON --M $M --seed $s --tag _sym_bc10 2>&1 | grep --line-buffered -v -e Warn -e Consider > feat2_G_M${M}_res_s${s}.log
    [ -e $out ] && echo "$(date +%H:%M) done M$M s$s" >> queue_gate_ctrl.log || echo "$(date +%H:%M) FAILED M$M s$s" >> queue_gate_ctrl.log
  done; }
lane ${GPUS[0]} 10:0 & lane ${GPUS[1]} 10:1 & lane ${GPUS[2]} 10:2 & lane ${GPUS[3]} 40:1 40:2 & wait
touch GATE_CTRL_DONE
