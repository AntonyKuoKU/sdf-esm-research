#!/bin/bash
# How rough may the given rough shape be, in 3-D?  Start error of the six walls +-20 cm, +-50 cm, +-1 m (each wall 0.5-1.0 x the value, random sign).
# Box 5 x 4 x 3 m with flat walls (the truth of ident_box3d_M*_s*_f500_w10.json, start +-10 cm), boundary weight 10, 10 and 40 microphones x 3 trials.
# Same microphones and noise draws as those runs; the start errors of a trial are the +-10 cm ones times 2, 5, 10 (before clipping).
#   P0 : the stages of the earlier runs       100,200 ; +300 ; +500 Hz        wall step 1 cm
#   P1 : one more stage at 100 Hz in front    100 ; +200 ; +300 ; +500 Hz     wall step of the first stage = start error / 10
# The start walls are clipped so that all microphones and the source are inside the start box by 0.1 m (--start_keep; their positions are known).
# The GPUs are shared: one lane per GPU of the list, ONE job at a time per GPU, started only when that GPU has had no compute process for
# two checks 60 s apart.  Every lane takes the next job that is neither finished (result file) nor taken (lock directory).
#   bash queue_start_err.sh "0 1 2 3" [clean]     (clean: remove stale locks of a stopped queue first)
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=${1:-"0 1 2 3"}; [ "$2" = clean ] && rm -rf lock_start_*
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
run() { local g=$1 P=$2 e=$3 M=$4 s=$5; local T=_f500_w10_start${P}_e$e; [ "$P$e" = P00.1 ] && T=_f500_w10; local n=M${M}_s${s}$T; local out=ident_box3d_$n.json; [ -e $out ] && return 0
  mkdir lock_start_$n 2>/dev/null || return 0
  if [ $P = P1 ]; then X=(--stages "100;100,200;300;500" --lr_th0 $(awk "BEGIN{print ($e > 0.1) ? $e/10 : 0.01}")); else X=(--stages "100,200;300;500"); fi
  [ "$P$e" = P00.1 ] || X+=(--start_keep 0.1)
  until free $g && sleep 60 && free $g; do sleep 120; done
  if [ ! -e $out ]; then echo "$(date +%H:%M) start $n on GPU $g" >> queue_start_err.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_box3d.py --device cuda --M $M --seed $s "${X[@]}" --dens 6:8:0.2 --w_bc 10 --start_err $e --tag $T 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_$n.log
    if [ -e $out ]; then echo "$(date +%H:%M) done $n" >> queue_start_err.log; else echo "$(date +%H:%M) FAILED $n on GPU $g" >> queue_start_err.log; fi; fi
  rmdir lock_start_$n; }
JOBS=(); for c in "P1 0.5" "P0 0.2" "P0 0.5" "P0 0.1" "P1 1.0"; do for j in "10 0" "40 0" "10 1" "40 1" "10 2" "40 2"; do JOBS+=("$c $j"); done; done
lane() { for round in 1 2; do for j in "${JOBS[@]}"; do run $1 $j; done; done; }
for g in $GPUS; do lane $g & sleep 2; done; wait
n=$(ls ident_box3d_M{10,40}_s{0,1,2}_f500_w10_startP{0,1}_e*.json 2>/dev/null | wc -l)
echo "$(date +%H:%M) lanes on GPUs $GPUS finished: $n of 24 start-error results" >> queue_start_err.log; touch START_ERR_DONE
