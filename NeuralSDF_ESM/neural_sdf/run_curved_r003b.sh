#!/bin/zsh
cd "$(dirname "$0")/../esm_core"
while pgrep -f "run_shape.py --room" >/dev/null || pgrep -f run_star_rep.sh >/dev/null; do sleep 10; done
../.venv/bin/python ../neural_sdf/run_shape.py --room curved --variants hybrid-band --r0 0.03 --tag _r003b --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > ../neural_sdf/shape_curved_r003b.log
echo CURVED R003B DONE
