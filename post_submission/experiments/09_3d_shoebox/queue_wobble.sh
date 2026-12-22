#!/bin/bash
# Walls with a +-1 cm wobble (fem3d.py --wobble 0.01 --wseed 0): FEM truths, then the weight-10 identification with flat model walls on the
# same microphones / noise / start values as the flat-wall runs ident_box3d_M*_s*_f500_w10.json (two jobs at a time on one GPU).
#   bash queue_wobble.sh <gpu>
cd "$(dirname "$0")"; PY=${PY:-python}; g=${1:-0}; T=_wob10s0
$PY -u fem3d.py --freqs 100,200 --h 0.1 --wobble 0.01 --wseed 0 > fem_wob.log 2>&1
$PY -u fem3d.py --freqs 300,500 --h 0.0625 --wobble 0.01 --wseed 0 >> fem_wob.log 2>&1
run() { CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_box3d.py --device cuda --M $1 --seed $2 --stages "100,200;300;500" --dens 6:8:0.2 --w_bc 10 --fem_tag $T --tag _f500_w10$T 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_M$1_s$2_f500_w10$T.log; }
( run 10 0; run 10 2; run 20 0 ) & ( run 10 1; run 40 0; run 5 0 ) & wait
touch WOBBLE_DONE
