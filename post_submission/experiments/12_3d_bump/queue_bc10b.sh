#!/bin/bash
# Second part of the weight-10 rerun: further trials of the best setting (other microphone draws) for 10 / 40 / 20 microphones.
#   WAITLOG=<log> WAITFOR=<text> bash queue_bc10b.sh [gpu]     starts after <text> appears in <log> (to keep two jobs per GPU)
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; G=f0c2.2-1.4W0.7a+30; B="--out dsig --prior_l1 0.02"; cmd="until grep -q '${WAITFOR:-.}' ${WAITLOG:-queue_full.log}; do sleep 30; done;"
for r in "G_M10_dsigl1_s1 --M 10 --seed 1" "G_M10_dsigl1_s2 --M 10 --seed 2" "G_M40_dsigl1_s1 --M 40 --seed 1" "G_M40_dsigl1_s2 --M 40 --seed 2" "G_M20_dsigl1_s1 --M 20 --seed 1"; do
  tag=${r%% *}_bc10; args=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 --name $G $B $args --w_bc 10 --tag _$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > full_$tag.log;"
done
tmux new-session -d -s bump_bc10b "$cmd touch BC10B_DONE; echo BC10B DONE >> queue_full.log"; echo "queued the second weight-10 list on GPU $GPU" | tee -a queue_full.log
