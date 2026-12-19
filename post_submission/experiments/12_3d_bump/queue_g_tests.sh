#!/bin/bash
# Test matrix for the stronger wall feature (to 300 Hz, coarse FEM): priors, output map, number of microphones.  Two runs at a time on one GPU.
cd "$(dirname "$0")"; PY=${PY:-python}; N=f0c2.2-1.4W0.7a+30; export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=3
until [ -f fem_bump_${N}_f300_h0.125.npz ]; do sleep 20; done
C="--device cuda --name $N --stages 100,200;100,200;300 --h 0.125 --pe 4"
for M in 10 40; do $PY -u run_ident_bump3d.py $C --M $M --gradcheck 2 2>&1 | grep objective; done > g_truth.log
run() { $PY -u run_ident_bump3d.py $C "${@:2}" --tag _t_$1 2>&1 | grep --line-buffered -v -e Warn -e Consider > g_$1.log; }
export -f run; export PY C
printf '%s\n' "M10_base --M 10" "M40_base --M 40" "M10_l1 --M 10 --prior_l1 0.02" "M40_l1 --M 40 --prior_l1 0.02" "M10_dsig --M 10 --out dsig" "M40_dsig --M 40 --out dsig" \
              "M10_rect --M 10 --model rect" "M40_rect --M 40 --model rect" "M10_l1g --M 10 --prior_l1 0.02 --prior_grad 0.3" "M40_l1g --M 40 --prior_l1 0.02 --prior_grad 0.3" | xargs -P 2 -I{} bash -c 'run {}'
echo G_TESTS_DONE >> g_truth.log
