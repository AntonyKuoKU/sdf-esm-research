#!/bin/bash
# 16_3d_object_shape, rerun with a separate boundary weight for the object (walls 10, object 1): the objective scan (--jscan) showed that
# weight 10 on the object rows puts the minimum of the objective at 0.95-0.97 x the true size, weight 1 at 0.99-1.01.
# Shared job list with lock directories; one tmux session per lane:  bash queue_wobj.sh <gpu> <lane name>
cd "$(dirname "$0")"; PY=${PY:-python}; g=${1:-0}; lane=${2:-a}; mkdir -p locks_wobj
JOBS="nn:40:0 sh:40:0 shape:40:0 nn:40:1 sh:40:1 nn:40:2 sh:40:2 nn:10:0 sh:10:0 shape:10:0 nn:10:1 sh:10:1 nn:10:2 sh:10:2"
cmd="for j in $JOBS; do mkdir locks_wobj/\$j 2>/dev/null || continue; IFS=: read m M s <<< \$j; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_shape3d.py --device cuda --model \$m --M \$M --seed \$s --w_bc 10 --w_obj 1 --tag _wobj1 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_\${m}_M\${M}_s\${s}_wobj1.log; done; touch WOBJ_LANE_${g}${lane}_DONE"
tmux new-session -d -s wobj_${g}${lane} "$cmd"; echo "lane $lane on GPU $g started"
