#!/bin/zsh
# N6: rerun the Gaussian-basis 5-4 (a) protocol (res4) with the corrected sampler (gate dead zone is NOT in that script, only the
# local corner window of lib/geometry_sdf_proj.py) -> tag res4f, written into 5-4a_wall_bump/.  Starts when queue.sh is done.
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
until grep -q "QUEUE DONE" queue.log 2>/dev/null; do sleep 30; done
cd ../5-4a_wall_bump
for a in 10 30 5 20; do
  while [ "$(pgrep -f "run_ident_bump" | wc -l)" -ge 3 ]; do sleep 10; done
  echo "[$(date +%H:%M)] start res4f a$a" >> ../5-4d_neural_residual/queue.log
  ( $PY run_ident_bump.py --a 0.$(printf %02d $a) --stages "100,200;100,200;300;500;700,1000" --lr_w 0.01 --tag _res4f_a$a > ident_bump_res4f_a$a.log 2>&1; echo "[$(date +%H:%M)] end res4f a$a $(grep -c DONE ident_bump_res4f_a$a.log)" >> ../5-4d_neural_residual/queue.log ) &
  sleep 2
done
wait; echo "[$(date +%H:%M)] QUEUE2 DONE" >> ../5-4d_neural_residual/queue.log
