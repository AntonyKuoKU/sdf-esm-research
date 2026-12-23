#!/bin/zsh
# C1 again with the wall residual of 06_identification 5-4 (h): two-sided bounded output (bump channel minus dent channel, -20..+40 cm)
# and no corner gate (--r_in 0 --r0 0.02), as decided at the meeting of 12/23.  Same truth, microphones, noise and start values as
# closed_loop_rect_M{5,10,20,40}.json (linear output + gate).  Four runs at a time, two threads each.
cd "$(dirname "$0")"; PY=${PY:-../../../../.venv/bin/python}; export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for M in 10 40 5 20; do
  $PY run_closed_loop_rect.py --M $M --out_w dsig --r_in 0 --r0 0.02 --tag _M${M}_dsig_nogate > closed_loop_rect_M${M}_dsig_nogate.log 2>&1 &
done
wait; echo "QUEUE C1 DSIG DONE $(date)"
