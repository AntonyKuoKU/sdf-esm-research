#!/bin/zsh
cd "$(dirname "$0")"  # outputs go next to this script
while pgrep -f "run_shape.py --room curved" >/dev/null; do sleep 10; done
${PYTHON:-python} run_shape.py --room starpillar_big --variants true csg-only pure-igr hybrid-band --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > shape_starpillar_big.log
echo STAR DONE
