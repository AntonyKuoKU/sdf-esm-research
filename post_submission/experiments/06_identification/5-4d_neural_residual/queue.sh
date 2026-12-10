#!/bin/zsh
# run the neural-residual sweep, 3 jobs in parallel (OMP 3 threads each); log per run next to the json
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
B="run_ident_bump_nn.py --stages 100,200;100,200;300;500;700,1000"; O="run_ident_obj_nn.py"
JOBS=(
 "$B --a 0.10 --tag _nn_a10|ident_bump_nn_a10.log"
 "$B --a 0.05 --tag _nn_a5|ident_bump_nn_a5.log"
 "$B --a 0.0 --tag _nn_a0|ident_bump_nn_a0.log"
 "$O --pe 4 --tag _nn_pe4|ident_obj_nn_pe4.log"
 "$B --a 0.10 --pe 5 --tag _nnpe5_a10|ident_bump_nnpe5_a10.log"
 "$B --a 0.30 --pe 5 --tag _nnpe5_a30|ident_bump_nnpe5_a30.log"
 "$B --a 0.10 --pe 7 --tag _nnpe7_a10|ident_bump_nnpe7_a10.log"
 "$B --a 0.30 --pe 7 --tag _nnpe7_a30|ident_bump_nnpe7_a30.log"
 "$O --pe 3 --tag _nn_pe3|ident_obj_nn_pe3.log"
 "$O --pe 5 --tag _nn_pe5|ident_obj_nn_pe5.log"
 "$B --a 0.10 --M 40 --tag _nn_a10_M40|ident_bump_nn_a10_M40.log"
 "$B --a 0.10 --M 40 --pe 7 --tag _nnpe7_a10_M40|ident_bump_nnpe7_a10_M40.log"
 "$O --pe 4 --M 40 --tag _nn_pe4_M40|ident_obj_nn_pe4_M40.log"
)
for j in "${JOBS[@]}"; do
  cmd="${j%%|*}"; lg="${j##*|}"
  while [ "$(pgrep -f "run_ident_(bump|obj)_nn.py" | wc -l)" -ge 3 ]; do sleep 10; done
  echo "[$(date +%H:%M)] start $lg" >> queue.log
  ( $PY ${=cmd} > "$lg" 2>&1; echo "[$(date +%H:%M)] end $lg $(grep -c 'DONE' "$lg")" >> queue.log ) &
  sleep 2
done
wait; echo "[$(date +%H:%M)] QUEUE DONE" >> queue.log
