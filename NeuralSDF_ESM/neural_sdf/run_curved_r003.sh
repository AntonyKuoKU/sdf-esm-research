#!/bin/zsh
cd "$(dirname "$0")/../esm_core"
while pgrep -f "run_shape.py --room starpillar_big" >/dev/null || pgrep -f run_star_queue.sh >/dev/null; do sleep 10; done
../.venv/bin/python ../neural_sdf/run_shape.py --room curved --variants hybrid-band --r0 0.03 --tag _r003 --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > ../neural_sdf/shape_curved_r003.log
echo CURVED R003 DONE
