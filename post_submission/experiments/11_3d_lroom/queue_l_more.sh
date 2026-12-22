#!/bin/bash
# More trials of the L-room identification (weight 10): is the positive error of the notch wall y = 3 (+0.6..+8.2 mm in all 5 runs of 12/20) a bias?
# Same settings as queue_l_bc10.sh, new seeds: M10 seeds 3-9, M20 and M40 seeds 1-2.  Shared job list, one tmux session per lane.
#   bash queue_l_more.sh <gpu> <lane>
cd "$(dirname "$0")"; PY=${PY:-python}; g=${1:-0}; lane=${2:-a}; mkdir -p locks_more
JOBS="10:3 10:4 40:1 10:5 20:1 10:6 40:2 10:7 20:2 10:8 10:9"
cmd="for j in $JOBS; do mkdir locks_more/\$j 2>/dev/null || continue; IFS=: read M s <<< \$j; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_l3d.py --device cuda --M \$M --seed \$s --wedge 4,1.5 --w_bc 10 --tag _w4_bc10 2>&1 | grep --line-buffered -v -e Warn -e Consider > l_M\${M}_s\${s}_bc10.log; done; touch LMORE_LANE_${g}${lane}_DONE"
tmux new-session -d -s lmore_${g}${lane} "$cmd"; echo "lane $lane on GPU $g started"
