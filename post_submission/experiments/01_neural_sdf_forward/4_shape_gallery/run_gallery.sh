#!/bin/zsh
# Build the FEM caches one at a time (memory!), then train the three new rooms in parallel.
cd "$(dirname "$0")"  # outputs go next to this script
for r in curved starpillar lroom_skel; do ${PYTHON:-python} run_shape.py --room $r --fem-only 2>&1 | grep -v Warning; done
for r in curved starpillar lroom_skel; do
  (OMP_NUM_THREADS=3 ${PYTHON:-python} run_shape.py --room $r --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > shape_$r.log) &
done
wait
echo GALLERY DONE
