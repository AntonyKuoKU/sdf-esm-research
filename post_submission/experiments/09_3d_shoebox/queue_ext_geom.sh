#!/bin/bash
# An externally measured shape used as is versus the shape refined with the microphones, in 3-D (3-D counterpart of 06_identification/queue_ext_geom.sh).
# Box 5 x 4 x 3 m, boundary weight 10, 10 and 40 microphones x 3 trials, the microphones and noise of ident_box3d_M*_s*_f500_w10*.json.
# The external shape is a box whose six walls are off by eps x (0.5 ... 1.0), random sign (the start value that --start_err eps draws for the trial).
#   fix : walls kept at the external shape, admittances identified from the microphones                          --fix_walls 1
#   ref : walls and admittances identified, the external shape is only the start value (= the proposed method)   (eps = 10 cm: the earlier runs)
# Stages 100,200 ; +300 ; +500 Hz as in the earlier runs.  Reconstruction of all cases afterwards: run_ext_geom3d.py.
#   bash queue_ext_geom.sh "<gpu list, a GPU may appear twice = two jobs at a time>" "<fem tag: '' flat walls, _wob10s0 walls with a +-1 cm wobble>" [clean]
# A job starts only when its GPU has had no compute process of ANOTHER user for two checks 60 s apart.
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=${1:-"0"}; FT=$2; [ "$3" = clean ] && rm -rf lock_ext_*
free() { for p in $(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o user= -p $p)" = "$USER" ] || return 1; done; return 0; }
run() { local g=$1 c=$2 e=$3 M=$4 s=$5; local T=_f500_w10${FT}_ext${c}_e$e; [ "$c$e" = ref0.1 ] && T=_f500_w10$FT; local n=M${M}_s${s}$T; local out=ident_box3d_$n.json; [ -e $out ] && return 0
  mkdir lock_ext_$n 2>/dev/null || return 0
  X=(); [ $c = fix ] && X=(--fix_walls 1); [ -n "$FT" ] && X+=(--fem_tag $FT)
  until free $g && sleep 60 && free $g; do sleep 120; done
  if [ ! -e $out ]; then echo "$(date +%d-%H:%M) start $n" >> queue_ext_geom.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_box3d.py --device cuda --M $M --seed $s --stages "100,200;300;500" "${X[@]}" --dens 6:8:0.2 --w_bc 10 --start_err $e --tag $T 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_$n.log
    if [ -e $out ]; then echo "$(date +%d-%H:%M) done $n" >> queue_ext_geom.log; else echo "$(date +%d-%H:%M) FAILED $n" >> queue_ext_geom.log; fi; fi
  rmdir lock_ext_$n; }
JOBS=(); for c in "fix 0.01" "fix 0.003" "fix 0.03" "fix 0" "fix 0.1" "ref 0.1" "ref 0.01" "ref 0.003" "ref 0.03"; do for j in "10 0" "40 0" "10 1" "40 1" "10 2" "40 2"; do JOBS+=("$c $j"); done; done
lane() { for round in 1 2; do for j in "${JOBS[@]}"; do run $1 $j; done; done; }
for g in $GPUS; do lane $g & sleep 5; done; wait
n=$(ls ident_box3d_M{10,40}_s{0,1,2}_f500_w10${FT}_ext{fix,ref}_e*.json 2>/dev/null | wc -l)
echo "$(date +%d-%H:%M) lanes finished (fem tag '$FT'): $n of 48 results" >> queue_ext_geom.log; touch EXT_GEOM_DONE$FT
