#!/bin/zsh
# 5-4 (f) queue: bounded residual output (a_max tanh / a_max sigmoid, professor's 12/16 suggestion) vs the unbounded output of 5-4 (d),
# with and without the 5 mm step cap.  Script: ../5-4e_dent_multiwall/run_ident_feat_nn.py (--out, --a_max, --b0, --psi_cap).
# Run: nohup ./queue.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"; PY=/Users/antonykuo/Desktop/sdf-esm-research/.venv/bin/python; export OMP_NUM_THREADS=3
$PY ../5-4e_dent_multiwall/build_fem_refs.py "0:2.6:0.5:0.20" "0:2.6:0.5:0.30" > fem_build.log 2>&1
R="../5-4e_dent_multiwall/run_ident_feat_nn.py --outdir ."; B20="--feats 0:2.6:0.5:0.20"; B30="--feats 0:2.6:0.5:0.30"; D10="--feats 0:2.6:0.5:-0.10"
T="--out tanh --a_max 0.40 --psi_cap 0"; S="--out sigmoid --a_max 0.40 --b0 -4 --psi_cap 0"
JOBS=(
 "$R $B20 --tag _lin_cap_a20|lin_cap_a20.log"
 "$R $B20 --psi_cap 0 --tag _lin_nocap_a20|lin_nocap_a20.log"
 "$R $B20 $T --tag _tanh_nocap_a20|tanh_nocap_a20.log"
 "$R $B20 $S --tag _sig_nocap_a20|sig_nocap_a20.log"
 "$R $B30 $T --tag _tanh_nocap_a30|tanh_nocap_a30.log"
 "$R $B30 $S --tag _sig_nocap_a30|sig_nocap_a30.log"
 "$R $D10 $T --tag _tanh_nocap_dent10|tanh_nocap_dent10.log"
 "$R $D10 $S --tag _sig_nocap_dent10|sig_nocap_dent10.log"
 "$R $B30 $T --M 40 --tag _tanh_nocap_a30_M40|tanh_nocap_a30_M40.log"
)
for j in "${JOBS[@]}"; do
  cmd="${j%%|*}"; lg="${j##*|}"
  while [ "$(pgrep -f "run_ident_feat_nn.py" | wc -l)" -ge 3 ]; do sleep 10; done
  echo "[$(date +%H:%M)] start $lg" >> queue.log
  ( $PY ${=cmd} > "$lg" 2>&1; echo "[$(date +%H:%M)] end $lg $(grep -c 'IDENT FEAT NN DONE' "$lg")" >> queue.log ) &
  sleep 2
done
wait; echo "[$(date +%H:%M)] QUEUE DONE" >> queue.log
