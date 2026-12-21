#!/bin/bash
# Dents and features on two walls (3-D counterpart of 06_identification 5-4 (e)).  Nothing about the features is told to the model:
# all six faces carry the neural residual, two-sided bounded output -40 ... +40 cm (--a_min 0.40), Laplace prior, boundary weight 10.
#   truths   D  : dent  -30 cm on the face x = 0                      (mirror image of the bump of the main experiment)
#            BB : bump  +30 cm on x = 0  and  bump +30 cm on y = 4
#            BD : bump  +30 cm on x = 0  and  dent -30 cm on y = 4
#            G  : bump  +30 cm on x = 0  (main experiment; one run to check that the wider output range -40 ... +40 cm changes nothing)
#   runs     residual model with 40 and 10 microphones, trials 0-2; control without the residual with 40 microphones, trial 0
# Each lane is one tmux session on one GPU; a run starts when the FEM truth of its room exists (fem3d_bump.py, 500 Hz is written last).
#   bash queue_feat2.sh "3 4 5 6"      four GPUs
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=(${1:-0 1 2 3})
declare -A NAME=([G]="f0c2.2-1.4W0.7a+30" [D]="f0c2.2-1.4W0.7a-30" [BB]="f0c2.2-1.4W0.7a+30_f3c3.2-1.5W0.7a+30" [BD]="f0c2.2-1.4W0.7a+30_f3c3.2-1.5W0.7a-30")
LANE0="G:40:res:0 D:40:res:0 D:10:res:0 BD:40:res:0 BD:10:res:0 BD:40:rect:0"
LANE1="D:40:res:1 D:10:res:1 D:40:rect:0 BD:40:res:1 BD:10:res:1"
LANE2="BB:40:res:0 BB:10:res:0 BB:40:res:2 BB:10:res:2 BD:40:res:2"
LANE3="BB:40:res:1 BB:10:res:1 BB:40:rect:0 D:40:res:2 D:10:res:2 BD:10:res:2"
i=0
for lane in "$LANE0" "$LANE1" "$LANE2" "$LANE3"; do
  g=${GPUS[$i]}; cmd=""
  for r in $lane; do
    IFS=: read c M model s <<< "$r"; n=${NAME[$c]}
    if [ $model = res ]; then extra="--out dsig --a_min 0.40 --prior_l1 0.02"; tag=_sym_bc10; else extra="--model rect"; tag=_bc10; fi
    lg=feat2_${c}_M${M}_${model}_s${s}.log
    cmd="$cmd until [ -f fem_bump_${n}_f500_h0.0625.npz ]; do sleep 60; done; sleep 60; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 --name $n --M $M --seed $s $extra --w_bc 10 --tag $tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > $lg;"
  done
  tmux new-session -d -s feat2_$i "$cmd touch FEAT2_${i}_DONE"; echo "lane $i on GPU $g: $lane"; i=$((i + 1))
done
