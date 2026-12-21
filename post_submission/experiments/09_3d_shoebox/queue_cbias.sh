#!/bin/bash
# Sound-speed error of the model (3-D counterpart of 06_identification 5-3 (f)): the model assumes c0 (1 + eps), the FEM data stay at c0.
# Box identification as in the addendum of 12/20 (boundary weight 10, 100,200 -> +300 -> +500 Hz), eps = +1, +2, -1, +0.3 %,
# 10 microphones x trials 0-2 and 40 microphones x trial 0 (same microphones, noise and start values as ident_box3d_M*_s*_f500_w10.json).
#   bash queue_cbias.sh [gpu]
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; cmd=""
for e in 0.01 0.02 -0.01 0.003; do
  for r in 10:0 10:1 10:2 40:0; do
    IFS=: read M s <<< "$r"; tag=_f500_w10_c${e}
    cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_box3d.py --device cuda --M $M --seed $s --stages '100,200;300;500' --dens 6:8:0.2 --w_bc 10 --c_bias $e --tag $tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_M${M}_s${s}${tag}.log;"
  done
done
tmux new-session -d -s cbias "$cmd touch CBIAS_DONE"; echo "sound-speed queue started on GPU $GPU"
