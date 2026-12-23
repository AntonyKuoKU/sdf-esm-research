#!/bin/bash
# Size and shape of the wall wobble: the weight-10 identification with flat model walls (as queue_wobble.sh) for the truths of
# queue_wobble_amp_fem.sh.  Same microphones / noise / start values as the flat-wall runs ident_box3d_M*_s*_f500_w10.json and the
# +-1 cm, shape-0 runs (*_wob10s0.json).
# The GPUs are shared: one lane per GPU of the list, ONE job at a time per GPU, started only when that GPU has had no compute process for
# two checks 60 s apart.  Every lane takes the next job that is neither finished (result file) nor taken (lock directory); a job that
# fails (e.g. out of memory because another user started on the same GPU) is released and retried in a later round (three rounds).
#   bash queue_wobble_amp.sh "0 1 2 3" [clean]     (clean: remove stale locks of a stopped queue first)
cd "$(dirname "$0")"; PY=${PY:-python}; GPUS=${1:-"0 1 2 3"}; [ "$2" = clean ] && rm -rf lock_wobamp_*
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
run() { local g=$1 n=M$2_s$3_f500_w10$4; local out=ident_box3d_$n.json; [ -e $out ] && return 0; mkdir lock_wobamp_$n 2>/dev/null || return 0
  until free $g && sleep 60 && free $g; do sleep 120; done
  if [ ! -e $out ]; then echo "$(date +%H:%M) start $n on $(hostname -s | tr -d a-z) GPU $g" >> queue_wobble_amp.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 $PY -u run_ident_box3d.py --device cuda --M $2 --seed $3 --stages "100,200;300;500" --dens 6:8:0.2 --w_bc 10 --fem_tag $4 --tag _f500_w10$4 2>&1 | grep --line-buffered -v -e Warn -e Consider > ident_$n.log
    if [ -e $out ]; then echo "$(date +%H:%M) done $n" >> queue_wobble_amp.log; else echo "$(date +%H:%M) FAILED $n on GPU $g" >> queue_wobble_amp.log; fi; fi
  rmdir lock_wobamp_$n; }
lane() { for round in 1 2 3; do for T in _wob10s1 _wob10s2 _wob5s0 _wob20s0; do for j in "10 0" "10 1" "10 2" "20 0" "40 0" "5 0"; do run $1 $j $T; done; done; done; }
for g in $GPUS; do lane $g & sleep 2; done; wait
echo "$(date +%H:%M) lanes on GPUs $GPUS finished: $(ls ident_box3d_M*_f500_w10_wob{10s1,10s2,5s0,20s0}.json 2>/dev/null | wc -l) of 24 results" >> queue_wobble_amp.log
[ "$(ls ident_box3d_M*_f500_w10_wob{10s1,10s2,5s0,20s0}.json 2>/dev/null | wc -l)" -eq 24 ] && touch WOBBLE_AMP_DONE
