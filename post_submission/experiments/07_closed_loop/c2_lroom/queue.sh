#!/bin/zsh
# C2 queue: closed loop on the realistic L-room, L skeleton + neural residuals (mixed FD/analytic gradient, wedge basis), M = 5 / 10 / 20 / 40.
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
  while [ "$(pgrep -f run_closed_loop_lroom.py | wc -l)" -ge $MAXP ]; do sleep 30; done
  tag=$(echo "$j" | sed -E 's/.*--tag (_[A-Za-z0-9_]+).*/\1/')
  echo "[$(date +%H:%M)] start closed_loop_lroom$tag.log"
  ( $PY run_closed_loop_lroom.py ${=j} > closed_loop_lroom$tag.log 2>&1; echo "[$(date +%H:%M)] end closed_loop_lroom$tag.log $?" ) &
  sleep 5
done
wait
echo "QUEUE DONE"
