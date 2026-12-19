#!/bin/bash
# Third part of the full runs: repeat the best setting of the first two parts (bounded output + Laplace prior), which had a single trial,
# with other microphone draws and with fewer microphones.  One sequential list per A100, each in its own tmux session.
cd "$(dirname "$0")"; PY=${PY:-python}; G=f0c2.2-1.4W0.7a+30; A=f2c2.6-1.4W0.5a+20; B="--out dsig --prior_l1 0.02"
lane() {
  gpu=$1; shift; cmd=""; for r in "$@"; do tag=${r%% *}; args=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 $args --tag _$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > full_$tag.log;"; done
  tmux new-session -d -s full3_gpu$gpu "$cmd echo LANE3_$gpu DONE >> queue_full.log"; echo "started lane on GPU $gpu: $*" | tee -a queue_full.log
}
lane 0 "G_M40_dsigl1_s1 --name $G --M 40 $B --seed 1" "G_M20_dsigl1_s0 --name $G --M 20 $B" "A_M40_dsigl1_s0 --name $A --M 40 $B"
lane 1 "G_M40_dsigl1_s2 --name $G --M 40 $B --seed 2" "G_M10_dsigl1_s0 --name $G --M 10 $B" "G_M20_dsigl1_s1 --name $G --M 20 $B --seed 1"
