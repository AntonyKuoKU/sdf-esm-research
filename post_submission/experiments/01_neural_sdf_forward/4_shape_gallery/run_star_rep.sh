#!/bin/zsh
cd "$(dirname "$0")"  # outputs go next to this script
while pgrep -f "run_shape.py --room" >/dev/null || pgrep -f run_curved_r003.sh >/dev/null; do sleep 10; done
${PYTHON:-python} run_shape.py --room starpillar_big --variants hybrid-band --rep 0.1 --tag _rep01 --pe 5 --iters 8000 --seeds 5 2>&1 | grep --line-buffered -v Warning > shape_starpillar_rep.log
echo STAR REP DONE
