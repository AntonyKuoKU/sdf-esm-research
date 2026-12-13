#!/bin/zsh
# C1 queue: closed loop on the realistic rectangle, skeleton + neural residuals, M = 5 / 10 / 20 / 40 (3 parallel).
# Run: nohup ./queue.sh > queue.log 2>&1 &
cd "$(dirname "$0")"
PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python
JOBS=(
  "--M 10 --tag _M10"
  "--M 40 --tag _M40"
  "--M 5 --tag _M5"
  "--M 20 --tag _M20"
)
MAXP=3
for j in "${JOBS[@]}"; do
  while [ "$(pgrep -f run_closed_loop_rect.py | wc -l)" -ge $MAXP ]; do sleep 30; done
  tag=$(echo "$j" | sed -E 's/.*--tag (_[A-Za-z0-9_]+).*/\1/')
  echo "[$(date +%H:%M)] start closed_loop_rect$tag.log"
  ( $PY run_closed_loop_rect.py ${=j} > closed_loop_rect$tag.log 2>&1; echo "[$(date +%H:%M)] end closed_loop_rect$tag.log $?" ) &
  sleep 5
done
wait
echo "QUEUE DONE"
