#!/bin/zsh
# Build the FEM caches one at a time (memory!), then train the three new rooms in parallel.
cd "$(dirname "$0")/../esm_core"
for r in curved starpillar lroom_skel; do ../.venv/bin/python ../neural_sdf/run_shape.py --room $r --fem-only 2>&1 | grep -v Warning; done
for r in curved starpillar lroom_skel; do
  (OMP_NUM_THREADS=3 ../.venv/bin/python ../neural_sdf/run_shape.py --room $r --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > ../neural_sdf/shape_$r.log) &
done
wait
echo GALLERY DONE
