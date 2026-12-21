#!/bin/bash
# Identification of the shoebox room with one spherical object (run_ident_obj3d.py), boundary weight 10, stages 100+200 -> +300 -> +500 Hz.
#   model obj : walls + admittances + centre and radius of the object (start: centre 20 cm off, radius 5 cm off), 40 and 10 microphones x 3
#               trials, 20 microphones x 1
#   model box : the object left out of the model (control), 40 and 10 microphones, trial 0
# One tmux session on one GPU; starts when the FEM truth at 500 Hz exists.
#   bash queue_obj.sh [gpu]
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; N=c3.3-2.5-1.4R0.4; cmd="until [ -f fem_obj_${N}_f500_h0.0625.npz ]; do sleep 60; done; sleep 60;"
for r in obj:40:0 obj:10:0 box:40:0 box:10:0 obj:40:1 obj:10:1 obj:40:2 obj:10:2 obj:20:0; do
  IFS=: read model M s <<< "$r"
  cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_obj3d.py --device cuda --name $N --model $model --M $M --seed $s 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_${model}_M${M}_s${s}.log;"
done
tmux new-session -d -s obj3d "$cmd touch OBJ_DONE"; echo "object queue started on GPU $GPU"
