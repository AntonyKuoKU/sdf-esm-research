#!/bin/bash
# Can the edge gate be removed when the feature lies next to an edge of its face?  (queue_nogate.sh / queue_gate_ctrl.sh tested the
# centre of the face only, where the gate does not act.)  The bump of the main truth (+30 cm, radius 0.7 m, face x = 0) is moved so that
# its rim touches
#   E : one edge   (centre y = 0.7, z = 1.4: touches the edge with the face y = 0)            f0c0.7-1.4W0.7a+30
#   C : two edges  (centre y = 0.7, z = 0.7: touches the edges with y = 0 and with the floor)  f0c0.7-0.7W0.7a+30
# With the gate (--r_in 0.10 --r0 0.30) the residual is zero within 0.1 m of an edge and reduced up to 0.3 m, where the true bump is
# up to 18 cm high.  g = with the gate, n = without (--r_in 0 --r0 0.02); both with the two-sided output -40 ... +40 cm, 40 microphones.
# Truth first (CPU, about 0.5-1.5 h per room):
#   python fem3d_bump.py --feats "0:0.7:1.4:0.7:0.30" --freqs 100,200 --h 0.1;  python fem3d_bump.py --feats "0:0.7:1.4:0.7:0.30" --freqs 300,500 --h 0.0625
#   python fem3d_bump.py --feats "0:0.7:0.7:0.7:0.30" --freqs 100,200 --h 0.1;  python fem3d_bump.py --feats "0:0.7:0.7:0.7:0.30" --freqs 300,500 --h 0.0625
# One lane per GPU; a run waits for the truth of its room (the 500 Hz file is written last) and for its GPU to be idle.
#   bash queue_edge.sh "1 E:g:0 E:n:2" "2 E:n:0 C:g:0"        each argument = GPU followed by its runs room:g|n:trial
cd "$(dirname "$0")"; PY=${PY:-python}; declare -A NAME=([E]=f0c0.7-1.4W0.7a+30 [C]=f0c0.7-0.7W0.7a+30)
COMMON="--device cuda --pe 4 --out dsig --a_min 0.40 --prior_l1 0.02 --w_bc 10 --M 40"
free() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]; }
lane() { local g=$1; shift
  for r in "$@"; do IFS=: read R c s <<< "$r"; local n=${NAME[$R]} x="" tag=_sym_bc10
    [ $c = n ] && { x="--r_in 0 --r0 0.02"; tag=_sym_bc10_nogate; }
    out=ident_bump3d_${n}_res_M40_s${s}${tag}.json; [ -e $out ] && continue
    until [ -e fem_bump_${n}_f500_h0.0625.npz ]; do sleep 120; done; sleep 60
    until free $g && sleep 60 && free $g; do sleep 120; done
    echo "$(date +%d-%H:%M) start $R $c s$s on GPU $g" >> queue_edge.log
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py $COMMON --name $n --seed $s $x --tag $tag 2>&1 | grep --line-buffered -v -e Warn -e Consider > edge_${R}_${c}_M40_s${s}.log
    [ -e $out ] && echo "$(date +%d-%H:%M) done $R $c s$s" >> queue_edge.log || echo "$(date +%d-%H:%M) FAILED $R $c s$s" >> queue_edge.log
  done; }
for spec in "$@"; do lane $spec & done; wait
echo "$(date +%d-%H:%M) lanes finished: $*" >> queue_edge.log
