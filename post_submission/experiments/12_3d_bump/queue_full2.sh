#!/bin/bash
# Second part of the full runs: the controls and the weak-feature case, moved from the A6000s (an order of magnitude slower in double
# precision) to the A100s once their first lanes have finished.
cd "$(dirname "$0")"; PY=${PY:-python}; G=f0c2.2-1.4W0.7a+30; A=f2c2.6-1.4W0.5a+20
lane2() {  # gpu, runs...
  gpu=$1; shift; until grep -q "LANE_$gpu DONE" queue_full.log; do sleep 30; done
  for r in "$@"; do tag=${r%% *}; args=${r#* }; CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 $args --tag _$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > full_$tag.log; done
  echo "LANE2_$gpu DONE" >> queue_full.log
}
for g in 4 5 6 7; do tmux kill-session -t full_gpu$g 2>/dev/null; done; sleep 2; rm -f full_G_M40_rect_s0.log full_G_M10_rect_s0.log full_G_M20_rect_s0.log full_A_M40_dsig_s0.log
lane2 0 "G_M40_rect_s0 --name $G --M 40 --model rect" "G_M10_rect_s0 --name $G --M 10 --model rect" "G_M20_dsig_s1 --name $G --M 20 --out dsig --seed 1" "G_M40_dsigl1_s0 --name $G --M 40 --out dsig --prior_l1 0.02" &
lane2 1 "G_M20_rect_s0 --name $G --M 20 --model rect" "A_M40_dsig_s0 --name $A --M 40 --out dsig" "A_M40_rect_s0 --name $A --M 40 --model rect" "A_M10_dsig_s0 --name $A --M 10 --out dsig" &
wait; echo FULL_ALL_DONE >> queue_full.log
