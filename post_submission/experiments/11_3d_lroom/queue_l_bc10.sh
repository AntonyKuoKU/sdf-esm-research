#!/bin/bash
# Rerun of the L-room identification with the boundary weight 10 (09_3d_shoebox/README.md, addendum of 12/20): same microphones, noise
# draws, start values and staging as queue_l.sh; two sequential lists on one A100, each in its own tmux session.
#   bash queue_l_bc10.sh [gpu]        WAIT=<file>: the second list starts only after this file exists (to keep two jobs per GPU)
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; WAIT=${WAIT:-.}; W="--wedge 4,1.5 --w_bc 10"
lane() {  # name, command prefix, runs "M seed" ...
  name=$1; cmd=$2; shift 2
  for r in "$@"; do set -- $r; cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_l3d.py --device cuda --M $1 --seed $2 $W --tag _w4_bc10 2>&1 | grep --line-buffered -v -e Warn -e Consider > l_M$1_s$2_bc10.log;"; done
  tmux new-session -d -s lbc_$name "$cmd echo LANE_BC_$name DONE >> queue_l.log"; echo "started lane $name on GPU $GPU" | tee -a queue_l.log
}
lane a "" "10 0" "10 1" "5 0"
lane b "until [ -e $WAIT ]; do sleep 30; done;" "40 0" "20 0" "10 2"
