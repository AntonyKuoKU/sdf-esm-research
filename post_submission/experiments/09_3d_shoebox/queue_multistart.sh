#!/bin/bash
# Multi-start in 3-D: can a rough shape with +-50 cm / +-1 m of error be used by starting from several shapes and keeping the solution with the
# smallest final objective?  Box 5 x 4 x 3 m, flat walls, boundary weight 10, 10 and 40 microphones x 3 trials (the runs of queue_start_err.sh, P1).
#   start 0     : the given rough shape (ident_box3d_M*_s*_f500_w10_startP1_e*.json of queue_start_err.sh)
#   starts 1..4 : the given rough shape with every wall shifted by start error x U(-1, 1), clipped again (--start_k; no knowledge of the truth)
# Stages 100 ; +200 ; +300 ; +500 Hz, wall step of the first stage = start error / 10 (P1).  Same microphones and noise for all starts of a trial.
# One lane per GPU of the list, one job at a time per GPU, started only when that GPU has had no compute process for two checks 60 s apart.
#   bash queue_multistart.sh "0 1" [clean]     (clean: remove stale locks of a stopped queue first)
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=${1:-"0 1"}; [ "$2" = clean ] && rm -rf lock_ms_*
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
run() { local g=$1 e=$2 M=$3 s=$4 k=$5; local T=_f500_w10_startP1_e${e}_k$k; local n=M${M}_s${s}$T; local out=ident_box3d_$n.json; [ -e $out ] && return 0
  mkdir lock_ms_$n 2>/dev/null || return 0
  until free $g && sleep 60 && free $g; do sleep 120; done
  if [ ! -e $out ]; then echo "$(date +%d-%H:%M) start $n" >> queue_multistart.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_box3d.py --device cuda --M $M --seed $s --stages "100;100,200;300;500" --lr_th0 $(awk "BEGIN{print $e/10}") --start_keep 0.1 --start_k $k \
      --dens 6:8:0.2 --w_bc 10 --start_err $e --tag $T 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_$n.log
    if [ -e $out ]; then echo "$(date +%d-%H:%M) done $n" >> queue_multistart.log; else echo "$(date +%d-%H:%M) FAILED $n" >> queue_multistart.log; fi; fi
  rmdir lock_ms_$n; }
JOBS=(); for k in 1 2 3 4; do for e in 0.5 1.0; do for j in "10 0" "40 0" "10 1" "40 1" "10 2" "40 2"; do JOBS+=("$e $j $k"); done; done; done
lane() { for round in 1 2; do for j in "${JOBS[@]}"; do run $1 $j; done; done; }
for g in $GPUS; do lane $g & sleep 2; done; wait
n=$(ls ident_box3d_M{10,40}_s{0,1,2}_f500_w10_startP1_e*_k*.json 2>/dev/null | wc -l)
echo "$(date +%d-%H:%M) lanes finished: $n of 48 multi-start results" >> queue_multistart.log; touch MULTISTART_DONE
