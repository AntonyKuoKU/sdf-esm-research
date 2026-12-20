#!/bin/bash
# Rerun of the wall-feature identification with the boundary weight 10 (09_3d_shoebox/README.md, addendum of 12/20): the best setting
# (bounded output + Laplace prior) and the control without the residual, same microphones / noise / start as queue_full*.sh.
#   bash queue_bc10.sh [gpu]        one sequential list in a tmux session; writes BC10_DONE when finished
cd "$(dirname "$0")"; PY=${PY:-python}; GPU=${1:-0}; G=f0c2.2-1.4W0.7a+30; B="--out dsig --prior_l1 0.02"; cmd=""
for r in "G_M40_dsigl1_s0 --name $G --M 40 $B" "G_M40_rect_s0 --name $G --M 40 --model rect" "G_M10_dsigl1_s0 --name $G --M 10 $B" "G_M10_rect_s0 --name $G --M 10 --model rect" \
         "G_M20_dsigl1_s0 --name $G --M 20 $B" "G_M20_rect_s0 --name $G --M 20 --model rect"; do
  tag=${r%% *}_bc10; args=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 $args --w_bc 10 --tag _$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > full_$tag.log;"
done
tmux new-session -d -s bump_bc10 "$cmd touch BC10_DONE; echo BC10 DONE >> queue_full.log"; echo "started the weight-10 list on GPU $GPU" | tee -a queue_full.log
