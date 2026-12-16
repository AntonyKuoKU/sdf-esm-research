#!/bin/zsh
# 5-4 (h) queue 2: seed 3 of the 5-4 (g) headline comparison, in place of seed 1.  Both seed-1 runs stopped BEFORE the identification
# started (lib/evalgeo.Context: one point of the 4 cm evaluation grid lies inside the true SDF but outside the FEM mesh for that wall
# wobble -> skfem "Point is outside of the mesh"); this is a set-up failure that does not depend on the model.
# Run: nohup ./queue2.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
$PY ../5-4e_dent_multiwall/build_fem_refs.py --seed=3 "0:0.4:0.4:0.20" > fem_build2.log 2>&1
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir . --marg 0.05 --feats 0:0.4:0.4:0.20 --seed 3"
( sleep 3000; pkill -f "tag _.*_c20_s3" ) & W=$!
$PY ${=R} --tag _lin_gate_c20_s3 > lin_gate_c20_s3.log 2>&1 &
$PY ${=R} --out sigmoid --a_max 0.40 --b0 -4 --r_in 0 --r0 0.02 --tag _sig_nogate_c20_s3 > sig_nogate_c20_s3.log 2>&1 &
$PY ${=R} --out dsig --a_max 0.40 --a_min 0.20 --b0 -4 --r_in 0 --r0 0.02 --tag _dsig_nogate_c20_s3 > dsig_nogate_c20_s3.log 2>&1 &
wait %2 %3 %4; kill $W 2>/dev/null
echo "[$(date +%H:%M)] QUEUE2 DONE $(grep -c 'IDENT FEAT NN DONE' *_c20_s3.log | tr '\n' ' ')" >> queue.log
