#!/bin/zsh
# 2-D check of the boundary weight (09_3d_shoebox/README.md, addendum of 12/20): rectangle (5-3 (d), walls + per-wall beta) and L-room
# (5-4 (c)) with weight 10, same microphones / noise / start as the weight-1 runs; plus the weight-1 rectangle at M = 40 (no earlier run).
#   nohup ./queue_bc10.sh > queue_bc10.log 2>&1 &
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}
( $PY 5-3d_likelihood/run_ident_lik.py --seeds 3 --w_bc 10 --tag _lowt_bc10 > 5-3d_likelihood/ident_lik_lowt_bc10.log 2>&1
  $PY 5-3d_likelihood/run_ident_lik.py --M 40 --seeds 3 --tag _lowt_M40 > 5-3d_likelihood/ident_lik_lowt_M40.log 2>&1 ) &
$PY 5-3d_likelihood/run_ident_lik.py --M 40 --seeds 3 --w_bc 10 --tag _lowt_M40_bc10 > 5-3d_likelihood/ident_lik_lowt_M40_bc10.log 2>&1 &
$PY 5-4c_lroom/run_ident_lroom.py --M 10 --w_bc 10 --tag _M10_bc10 > 5-4c_lroom/ident_lroom_M10_bc10.log 2>&1 &
$PY 5-4c_lroom/run_ident_lroom.py --M 40 --w_bc 10 --tag _M40_bc10 > 5-4c_lroom/ident_lroom_M40_bc10.log 2>&1 &
wait; echo "QUEUE BC10 DONE"
