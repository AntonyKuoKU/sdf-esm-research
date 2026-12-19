#!/bin/bash
# Second part: the same identification from model-generated observations with less noise (SNR 50 dB, 80 dB), to tell a bias of the
# objective (error independent of the noise) from an inefficient use of noisy data (error proportional to the noise).
cd "$(dirname "$0")"; PY=${PY:-python}; C="--device cuda --stages \"100,200;300;500\" --dens 6:8:0.2 --data esm"
lane() {
  name=$1; gpu=$2; shift 2; cmd=""
  for r in "$@"; do tag=${r%% *}; a=${r#* }; cmd="$cmd CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 $PY -u run_ident_box3d.py $C $a --tag _f500_$tag 2>&1 | grep --line-buffered -v -e Warn -e Consider -e 'if it %' > self_${tag}_\$(echo $a | tr -d ' -' | cut -c1-12).log;"; done
  tmux new-session -d -s self_$name "$cmd echo LANE2_$name DONE >> queue_selfdata.log"; echo "started lane $name on GPU $gpu: $*" | tee -a queue_selfdata.log
}
lane e 0 "esm_snr50 --M 40 --snr 50"
lane f 0 "esm_snr80 --M 40 --snr 80"
lane g 1 "esm_snr50 --M 10 --snr 50"
lane h 1 "esm_snr80 --M 10 --snr 80"
