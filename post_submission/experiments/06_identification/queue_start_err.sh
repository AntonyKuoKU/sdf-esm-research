#!/bin/zsh
# 5-3 (d): how rough may the given rough shape be?  Start error of the four walls +-10 cm ... +-1 m (each wall 0.5-1.0 x the value, random sign).
# Rectangle 5 x 4 m, true walls with the +-1 cm wobble (the room of ident_lik_lowt{,_M40}.json), no objects, weight 1, 10 and 40 microphones x 5 trials.
#   P0 : the protocol of all earlier runs      stages 100,200 ; +300,500 ; +700,1000     wall step 1 cm
#   P1 : one more stage at 100 Hz in front      stages 100 ; +200 ; +300,500 ; +700,1000  wall step of the first stage = start error / 10
# The start walls are clipped so that all microphones and the source are inside the start room by 0.1 m (--start_keep; their positions are known).
# At most five single-thread runs at a time.  Safe to start again after an interruption: finished trials are kept, logs are appended.
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}; export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; D=5-3d_likelihood
for c in "P1 1.0" "P1 0.5" "P1 0.2" "P1 0.1" "P0 0.5" "P0 0.2"; do for M in 10 40; do echo "$c $M"; done; done |
  xargs -P 5 -L 1 zsh -c 'if [ $1 = P1 ]; then X=(--stages "100;100,200;300,500;700,1000" --lr_th0 $(( $2 > 0.1 ? $2/10 : 0.01 ))); else X=(); fi
    L='$D'/ident_lik_start_$1_e$2_M$3.log; if [ -f $L ] && [ "$(tail -n 1 $L | grep -c "IDENT LIK DONE")" = 1 ]; then exit 0; fi   # finished earlier
    $0 '$D'/run_ident_lik.py --M $3 --seeds 5 --start_err $2 --start_keep 0.1 $X --tag _start_$1_e$2_M$3 >> $L 2>&1' $PY
echo "QUEUE START ERR DONE $(date)"
