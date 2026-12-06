#!/bin/zsh
# sequential queue: wait for the running lroom_skel job, then curved, then starpillar (one FEM reference in memory at a time)
cd "$(dirname "$0")/../esm_core"
while pgrep -f "run_shape.py --room lroom_skel" >/dev/null; do sleep 10; done
for r in curved starpillar; do
  ../.venv/bin/python ../neural_sdf/run_shape.py --room $r --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > ../neural_sdf/shape_$r.log
done
echo GALLERY SEQ DONE
