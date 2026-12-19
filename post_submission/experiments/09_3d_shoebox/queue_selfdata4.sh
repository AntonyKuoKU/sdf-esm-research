#!/bin/bash
# Fourth part: the remaining trials (5 microphones, trials 2 and 3 of 10 microphones) with boundary weight 10 and 100, FEM observations.
cd "$(dirname "$0")"; PY=${PY:-python}; C="--device cuda --stages \"100,200;300;500\" --dens 6:8:0.2"
lane() {
  name=$1; gpu=$2; shift 2; cmd=""
  for r in "$@"; do tag=${r%% *}; a=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_box3d.py $C $a --tag _f500_$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider -e 'if it %' > self_${tag}_\$(echo $a | tr -d ' -' | cut -c1-12).log;"; done
  tmux new-session -d -s self_$name "$cmd echo LANE4_$name DONE >> queue_selfdata.log"; echo "started lane $name on GPU $gpu: $*" | tee -a queue_selfdata.log
}
lane m 0 "w10 --M 5 --w_bc 10" "w10 --M 10 --seed 1 --w_bc 10"
lane n 0 "w100 --M 5 --w_bc 100" "w100 --M 10 --seed 1 --w_bc 100"
lane o 1 "w10 --M 10 --seed 2 --w_bc 10"
lane p 1 "w100 --M 10 --seed 2 --w_bc 100"
