#!/bin/bash
# Queue for the L-room identification on the GPU server: waits for the FEM truth, then starts one tmux session per run on an idle GPU.
#   bash queue_l.sh        (inside tmux)
cd "$(dirname "$0")"; PY=${PY:-python}
until grep -q FEML_DONE feml.log; do sleep 30; done
run() {  # gpu, session name, arguments
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)
  if [ "$used" -gt 500 ]; then echo "GPU $1 busy ($used MiB), skipped $2" | tee -a queue_l.log; return; fi
  tmux new-session -d -s $2 "CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 $PY -u run_ident_l3d.py --device cuda ${*:3} 2>&1 | grep --line-buffered -v -e Warn -e Consider | tee $2.log"
  echo "started $2 on GPU $1: ${*:3}" | tee -a queue_l.log
}
W="--wedge 4,1.5 --tag _w4"
run 0 l_M10_s0 --M 10 --seed 0 $W
run 5 l_M10_s1 --M 10 --seed 1 $W
run 6 l_M10_s2 --M 10 --seed 2 $W
run 7 l_M20_s0 --M 20 --seed 0 $W
# control without the edge functions (to 300 Hz), on the first GPU after the first run has finished
until grep -q "IDENT L3D DONE\|Traceback\|out of memory" l_M10_s0.log 2>/dev/null; do sleep 30; done
run 0 l_M10_s0_now --M 10 --seed 0 --wedge 0 --stages "100,200;300" --tag _nowedge
echo QUEUE_L_STARTED_ALL >> queue_l.log
