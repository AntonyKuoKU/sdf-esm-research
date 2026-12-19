#!/bin/bash
# Full runs (to 500 Hz, fine FEM) for the wall-feature experiment: one sequential list per GPU, each list in its own tmux session.
#   bash queue_full.sh        (starts the sessions; a GPU that is busy at launch is skipped)
cd "$(dirname "$0")"; PY=${PY:-python}; G=f0c2.2-1.4W0.7a+30; A=f2c2.6-1.4W0.5a+20
lane() {  # gpu, then one quoted argument string per run:  "tag args..."
  gpu=$1; shift; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)
  if [ "$used" -gt 500 ]; then echo "GPU $gpu busy ($used MiB), lane skipped: $*" | tee -a queue_full.log; return; fi
  cmd=""; for r in "$@"; do tag=${r%% *}; args=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 $args --tag _$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > full_$tag.log;"; done
  tmux new-session -d -s full_gpu$gpu "$cmd echo LANE_$gpu DONE >> queue_full.log"; echo "started lane on GPU $gpu: $*" | tee -a queue_full.log
}
lane 0 "G_M40_dsig_s0 --name $G --M 40 --out dsig" "G_M10_dsig_s0 --name $G --M 10 --out dsig" "G_M40_dsig_s1 --name $G --M 40 --out dsig --seed 1"
lane 1 "G_M20_dsig_s0 --name $G --M 20 --out dsig" "G_M40_l1_s0 --name $G --M 40 --prior_l1 0.02" "G_M40_dsig_s2 --name $G --M 40 --out dsig --seed 2"
lane 5 "G_M40_rect_s0 --name $G --M 40 --model rect"
lane 6 "G_M10_rect_s0 --name $G --M 10 --model rect"
lane 7 "G_M20_rect_s0 --name $G --M 20 --model rect"
lane 4 "A_M40_dsig_s0 --name $A --M 40 --out dsig" "A_M40_rect_s0 --name $A --M 40 --model rect"
