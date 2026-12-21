#!/bin/bash
# Robustness to the start value of the object (3-D counterpart of 06_identification 5-2 (b)): the start centre is moved 10 / 30 / 50 / 70 cm
# from the true centre (direction drawn per trial, the same direction for every distance; the main runs use 20 cm), radius error +-5 cm as before.
# 10 and 40 microphones x trials 0-2.  Same microphones, noise and wall start values as ident_obj3d_*_obj_M*_s*.json.
#   bash queue_offset.sh [gpu]
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; N=c3.3-2.5-1.4R0.4; cmd=""
for o in 0.5 0.7 0.3 0.1; do
  for r in 40:0 40:1 40:2 10:0 10:1 10:2; do
    IFS=: read M s <<< "$r"; tag=_os${o}
    cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_obj3d.py --device cuda --name $N --model obj --M $M --seed $s --obj_start $o --tag $tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_obj_M${M}_s${s}${tag}.log;"
  done
done
tmux new-session -d -s offset "$cmd touch OFFSET_DONE"; echo "object start-offset queue started on GPU $GPU"
