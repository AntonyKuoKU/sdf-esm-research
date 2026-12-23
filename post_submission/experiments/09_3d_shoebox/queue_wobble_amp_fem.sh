#!/bin/bash
# FEM truths for queue_wobble_amp.sh (CPU only, two lanes of 8 threads): walls with a +-1 cm wobble of shapes 1 and 2 (--wseed), and shape 0
# scaled to +-5 mm and +-2 cm.  -> fem_box_f*_h*_wob{10s1,10s2,5s0,20s0}.npz, logs fem_wob_amp_{a,b}.log
cd "$(dirname "$0")"; PY=${PY:-python}; export OMP_NUM_THREADS=8
fem() { $PY -u fem3d.py --freqs 100,200 --h 0.1 --wobble $1 --wseed $2 >> $3 2>&1; $PY -u fem3d.py --freqs 300,500 --h 0.0625 --wobble $1 --wseed $2 >> $3 2>&1; }
( fem 0.01 1 fem_wob_amp_a.log; fem 0.005 0 fem_wob_amp_a.log ) & ( fem 0.01 2 fem_wob_amp_b.log; fem 0.02 0 fem_wob_amp_b.log ) & wait
touch FEM_WOBBLE_AMP_DONE
