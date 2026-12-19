#!/bin/bash
# Identification from observations synthesised by the model itself (--data esm), and longer optimisation (300 iterations per stage).
# Four sequential lanes, two per A100, each in its own tmux session.   PY=<python> bash queue_selfdata.sh
cd "$(dirname "$0")"; PY=${PY:-python}; C="--device cuda --stages \"100,200;300;500\" --dens 6:8:0.2"
lane() {  # name, gpu, then one quoted string per run: "tag args..."
  name=$1; gpu=$2; shift 2; cmd=""
  for r in "$@"; do tag=${r%% *}; a=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_box3d.py $C $a --tag _f500_$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider -e 'if it %' > self_${tag}_\$(echo $a | tr -d ' -' | cut -c1-12).log;"; done
  tmux new-session -d -s self_$name "$cmd echo LANE_$name DONE >> queue_selfdata.log"; echo "started lane $name on GPU $gpu: $*" | tee -a queue_selfdata.log
}
lane a 0 "esm --M 40 --data esm" "esm --M 10 --seed 0 --data esm" "esm --M 5 --data esm"
lane b 1 "esm --M 20 --data esm" "esm --M 10 --seed 1 --data esm" "esm --M 10 --seed 2 --data esm"
lane c 0 "fem_it300 --M 40 --iters_per 300"
lane d 1 "esm_it300 --M 40 --data esm --iters_per 300"
