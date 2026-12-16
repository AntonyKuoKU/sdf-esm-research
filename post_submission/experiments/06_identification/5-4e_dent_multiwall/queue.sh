#!/bin/zsh
# 5-4 (e) queue: dents and two-wall features, neural residual (same settings as 5-4 (d)), 3 runs in parallel.
# Run: nohup ./queue.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
until [ "$(cat fem_build_*.log 2>/dev/null | grep -c 'FEM ready')" -ge 4 ]; do sleep 10; done
R="run_ident_feat_nn.py"
JOBS=(
 "$R --feats 0:2.6:0.5:-0.10 --tag _dent10|ident_feat_dent10.log"
 "$R --feats 0:2.6:0.5:-0.20 --tag _dent20|ident_feat_dent20.log"
 "$R --feats 0:2.6:0.5:0.10;1:2.2:0.5:-0.10 --tag _two_p10m10|ident_feat_two_p10m10.log"
 "$R --feats 0:2.6:0.5:0.10;1:2.2:0.5:-0.10 --M 40 --tag _two_p10m10_M40|ident_feat_two_p10m10_M40.log"
 "$R --feats 0:2.6:0.5:0.20;1:2.2:0.5:0.20 --tag _two_p20p20|ident_feat_two_p20p20.log"
 "$R --feats 0:2.6:0.5:0.20;1:2.2:0.5:0.20 --M 40 --tag _two_p20p20_M40|ident_feat_two_p20p20_M40.log"
)
for j in "${JOBS[@]}"; do
  cmd="${j%%|*}"; lg="${j##*|}"
  while [ "$(pgrep -f "run_ident_feat_nn.py" | wc -l)" -ge 3 ]; do sleep 10; done
  echo "[$(date +%H:%M)] start $lg" >> queue.log
  ( $PY ${=cmd} > "$lg" 2>&1; echo "[$(date +%H:%M)] end $lg $(grep -c 'IDENT FEAT NN DONE' "$lg")" >> queue.log ) &
  sleep 2
done
wait; echo "[$(date +%H:%M)] QUEUE DONE" >> queue.log
