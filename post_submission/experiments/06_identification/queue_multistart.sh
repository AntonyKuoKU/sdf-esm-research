#!/bin/bash
# 5-3 (d): multi-start.  Can a rough shape with +-50 cm / +-1 m of error be used by starting from several shapes and keeping the solution with
# the smallest final objective?  Rectangle 5 x 4 m, true walls with the +-1 cm wobble, no objects, weight 1, 10 and 40 microphones x 5 trials
# (the room, microphones, noise and stages of queue_start_err.sh, P1).
#   start 0     : the given rough shape (the same start as ident_lik_start_P1_e*_M*.json)
#   starts 1..4 : the given rough shape with every wall shifted by start error x U(-1, 1), clipped again (--start_k; no knowledge of the truth)
# The grid on which the boundary is extracted covers the start room + 2 x start error on every side (--dom; no knowledge of the truth).
# (A first attempt, tag _ms_, used the bounding box of the true room + 0.5 m: 23 of its 100 start rooms had a corner outside that grid and
# were sampled wrongly; see multistart_first_attempt.json and the README.)
# One single-thread process per (start error, microphones, trial, start); at most NPAR at a time.  Finished runs are kept when started again.
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; D=5-3d_likelihood
for k in 0 1 2 3 4; do for e in 0.5 1.0; do for M in 10 40; do for s in 0 1 2 3 4; do echo "$e $M $s $k"; done; done; done; done |
  xargs -P ${NPAR:-4} -L 1 bash -c 'T=_msd_e$1_M$2_s$3_k$4; L='$D'/ident_lik$T.log; if [ -f $L ] && [ "$(tail -n 1 $L | grep -c "IDENT LIK DONE")" = 1 ]; then exit 0; fi
    $0 '$D'/run_ident_lik.py --M $2 --first_seed $3 --seeds $(($3 + 1)) --start_err $1 --start_keep 0.1 --start_k $4 --dom $(awk "BEGIN{print 2*$1}") --stages "100;100,200;300,500;700,1000" --lr_th0 $(awk "BEGIN{print $1/10}") --tag $T > $L 2>&1' $PY
echo "QUEUE MULTISTART DONE $(date)"
