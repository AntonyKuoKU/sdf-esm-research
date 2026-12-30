#!/bin/bash
# All-at-once identification in 3-D (box + wall bump + sphere): the full model and three controls.
#   full  : residual on the six walls + object      noobj : residual, object left out      nores : box + object, no residual      box : neither
# 40 microphones x 3 trials for all four models, 10 microphones x 3 trials for the full model (15 runs).
# One lane per argument "<gpu>:<fwd|rev>"; a lane takes the next run that is neither finished (result file) nor taken (lock directory),
# going through the list forwards or backwards, and starts it only when its GPU has had no compute process of ANOTHER user for two checks
# 60 s apart.  The folder may be shared by several machines (the locks are directories in it).
#   bash queue_all.sh "0:fwd" "1:rev"
cd "$(dirname "$0")"; PY=${PY:-python}
free() { for p in $(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o user= -p $p)" = "$USER" ] || return 1; done; return 0; }
run() { local g=$1 m=$2 M=$3 s=$4; local n=${m}_M${M}_s$s; local out=ident_all3d_$n.json; [ -e $out ] && return 0
  mkdir lock_all_$n 2>/dev/null || return 0
  until free $g && sleep 60 && free $g; do sleep 120; done
  if [ ! -e $out ]; then echo "$(date +%d-%H:%M) start $n" >> queue_all.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_all3d.py --device cuda --model $m --M $M --seed $s 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_$n.log
    if [ -e $out ]; then echo "$(date +%d-%H:%M) done $n" >> queue_all.log; else echo "$(date +%d-%H:%M) FAILED $n" >> queue_all.log; fi; fi
  rmdir lock_all_$n; }
JOBS=("full 40 0" "full 40 1" "full 40 2" "full 10 0" "full 10 1" "full 10 2" "noobj 40 0" "nores 40 0" "noobj 40 1" "nores 40 1" "noobj 40 2" "nores 40 2" "box 40 0" "box 40 1" "box 40 2")
lane() { local g=${1%%:*} o=${1##*:} i; local n=${#JOBS[@]}
  for round in 1 2; do for ((i = 0; i < n; i++)); do if [ $o = rev ]; then run $g ${JOBS[$((n - 1 - i))]}; else run $g ${JOBS[$i]}; fi; done; done; }
for a in "$@"; do lane $a & sleep 5; done; wait
echo "$(date +%d-%H:%M) lanes finished ($#): $(ls ident_all3d_*_M*_s?.json 2>/dev/null | wc -l) of ${#JOBS[@]} results" >> queue_all.log
