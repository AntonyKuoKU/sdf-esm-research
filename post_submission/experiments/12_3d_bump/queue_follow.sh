#!/bin/bash
# Exploratory rerun of the dent truths with the equivalent sources following the dent (--src_follow 1) and a source distance of at most 0.1 m.
cd $HOME/sdf-esm-3d-bump; PY=$HOME/miniforge3/envs/esm3d/bin/python
declare -A NAME=([D]="f0c2.2-1.4W0.7a-30" [BD]="f0c2.2-1.4W0.7a+30_f3c3.2-1.5W0.7a-30")
for r in D:40:0 D:40:1 D:40:2 BD:40:0 BD:40:1 BD:40:2; do
  IFS=: read c M s <<< "$r"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY -u run_ident_bump3d.py --device cuda --pe 4 --name ${NAME[$c]} --M $M --seed $s --out dsig --a_min 0.40 --prior_l1 0.02 --w_bc 10 --src_follow 1 --cap 0.16:0.12:0.1 --tag _sym_bc10_follow 2>&1 | grep --line-buffered -v -e Warn -e Consider > follow_${c}_M${M}_res_s${s}.log
done
touch FOLLOW_DONE
