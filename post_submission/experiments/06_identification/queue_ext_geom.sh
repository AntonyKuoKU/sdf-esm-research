#!/bin/zsh
# 5-3 (d): an externally measured shape used as is versus the shape refined with the microphones.
# Rectangle 5 x 4 m, true walls with the +-1 cm wobble, no objects, weight 1, 10 and 40 microphones (the room, microphones and noise of queue_start_err.sh).
# The external shape is a rectangle whose walls are off by eps x (0.5 ... 1.0), random sign (eps = 0, 1 mm, 3 mm, 1 cm, 3 cm, 10 cm).
#   asis : no identification, reconstruction with the external shape (admittance 0.03 / rigid / true)        run_ext_geom.py
#   fix  : walls kept at the external shape, admittance identified from the microphones                       run_ident_lik.py --fix_walls 1
#   ref  : walls and admittance identified, the external shape is only the start value (= the proposed method) run_ident_lik.py
# fix and ref use the protocol of all earlier runs (stages 100,200 ; +300,500 ; +700,1000, wall step 1 cm).
# Three trials per set first, then extended to five (finished trials are kept).  At most NPAR (default 3) single-thread runs at a time.
# On battery the queue stops below 30 % (STOP_EXT); safe to start again, finished trials are kept and logs are appended.
cd "$(dirname "$0")"; PY=${PY:-../../../.venv/bin/python}; export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; D=5-3d_likelihood; rm -f STOP_EXT
( while sleep 120; do s=$(pmset -g batt | tail -n 1); p=$(echo "$s" | grep -oE "[0-9]+%" | tr -d %)
    if echo "$s" | grep -q discharging && [ "${p:-100}" -lt 30 ]; then touch STOP_EXT; echo "battery $p %: stopping $(date)"; pkill -f "$D/run_(ident_lik|ext_geom).py"; break; fi; done ) &
G=$!
jobs_list() {  # $1 = number of trials
  if [ $1 = 3 ]; then echo "asis 0 10 5"; echo "asis 0 40 5"; fi
  for e in 0 0.003 0.01 0.03 0.1; do for M in 10 40; do echo "fix $e $M $1"; done; done
  for e in 0.01 0.03 0.003 0.001; do for M in 10 40; do echo "ref $e $M $1"; done; done
}
for n in 3 5; do
  jobs_list $n | xargs -P ${NPAR:-3} -L 1 zsh -c '[ -e STOP_EXT ] && exit 0
    case $1 in
      asis) $0 '$D'/run_ext_geom.py --M $3 --seeds $4 >> '$D'/ext_geom_asis_M$3.log 2>&1 ;;
      fix)  $0 '$D'/run_ident_lik.py --M $3 --seeds $4 --start_err $2 --start_keep 0.1 --fix_walls 1 --tag _ext_fix_e$2_M$3 >> '$D'/ident_lik_ext_fix_e$2_M$3.log 2>&1 ;;
      ref)  $0 '$D'/run_ident_lik.py --M $3 --seeds $4 --start_err $2 --start_keep 0.1 --tag _ext_ref_e$2_M$3 >> '$D'/ident_lik_ext_ref_e$2_M$3.log 2>&1 ;;
    esac' $PY
  [ -e STOP_EXT ] && break; echo "pass with $n trials done $(date)"
done
kill $G 2>/dev/null
if [ -e STOP_EXT ]; then echo "QUEUE EXT GEOM STOPPED $(date)"; else echo "QUEUE EXT GEOM DONE $(date)"; fi
