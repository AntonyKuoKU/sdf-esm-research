#!/bin/zsh
# 5-4 (f) queue 3: the unbounded output WITH the step cap on the 30 cm bump (= the 5-4 (d) setting), rerun with this script
# so that every row of the comparison comes from the same code.  Starts after queue2.sh has finished.
# Run: nohup ./queue3.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=4
until grep -q "QUEUE DONE" queue2.log 2>/dev/null; do sleep 20; done
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir ."; B30="--feats 0:2.6:0.5:0.30"
echo "[$(date +%H:%M)] start" >> queue3.log
$PY ${=R} ${=B30} --tag _lin_cap_a30 > lin_cap_a30.log 2>&1 &
$PY ${=R} ${=B30} --M 40 --tag _lin_cap_a30_M40 > lin_cap_a30_M40.log 2>&1 &
wait; echo "[$(date +%H:%M)] QUEUE DONE" >> queue3.log
