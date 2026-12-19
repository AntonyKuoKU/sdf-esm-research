#!/bin/bash
# Third part: is the fixed weight 1 of the boundary-condition rows the reason why the identification does not reach the Cramer-Rao bound?
# The same runs with weight 10 and 100 (FEM observations; one run with model-generated observations).
cd "$(dirname "$0")"; PY=${PY:-python}; C="--device cuda --stages \"100,200;300;500\" --dens 6:8:0.2"
lane() {
  name=$1; gpu=$2; shift 2; cmd=""
  for r in "$@"; do tag=${r%% *}; a=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_box3d.py $C $a --tag _f500_$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider -e 'if it %' > self_${tag}_\$(echo $a | tr -d ' -' | cut -c1-12).log;"; done
  tmux new-session -d -s self_$name "$cmd echo LANE3_$name DONE >> queue_selfdata.log"; echo "started lane $name on GPU $gpu: $*" | tee -a queue_selfdata.log
}
lane i 0 "w10 --M 40 --w_bc 10" "w10 --M 20 --w_bc 10"
lane j 0 "w100 --M 40 --w_bc 100" "w100 --M 20 --w_bc 100"
lane k 1 "w10 --M 10 --w_bc 10" "w100 --M 10 --w_bc 100"
lane l 1 "esm_w100 --M 40 --w_bc 100 --data esm" "w1000 --M 40 --w_bc 1000"
