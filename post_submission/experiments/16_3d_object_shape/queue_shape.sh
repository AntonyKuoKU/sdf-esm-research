#!/bin/bash
# Identification runs of 16_3d_object_shape.  Every lane (one tmux session on one GPU) takes the next job that no lane has started yet
# (atomic mkdir of a lock directory), so lanes can be added later on other GPUs:   bash queue_shape.sh 2 5 6 7   (one lane per GPU)
cd "$(dirname "$0")"; PY=${PY:-python}
JOBS="nn:40:0 sh:40:0 nn:10:0 sh:10:0 sphere:40:0 shape:40:0 none:40:0 nn:40:1 sh:40:1 nn:40:2 sh:40:2 nn:10:1 sh:10:1 nn:10:2 sh:10:2 sphere:10:0 shape:10:0 none:10:0"
mkdir -p locks
for g in "$@"; do
  cmd="for j in $JOBS; do mkdir locks/\$j 2>/dev/null || continue; IFS=: read m M s <<< \$j; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_shape3d.py --device cuda --model \$m --M \$M --seed \$s 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_\${m}_M\${M}_s\${s}.log; done; touch LANE_${g}_DONE"
  tmux new-session -d -s shape_$g "$cmd"; echo "lane on GPU $g started"
done
