#!/bin/bash
# GPU seed runs, two lanes side by side inside ONE gpu-lock command (each model uses only about 0.4 GB of GPU memory):
#   lane A: crnn_M3f_s1, crnn_M3f_s2      lane B: pn_M3f_s1, pn_M3f_s2
# Same recipes as the seed-42 runs (batch size unchanged), resumable (--devam), finished jobs are skipped.
# Detached start from the project root:
#   nohup gpu-lock bash src/seri_gpu.sh
# Status: sonuclar/seri_durum.txt, logs: sonuclar/<name>.log

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2  # GPU lanes: few CPU threads each
DURUM=sonuclar/seri_durum.txt
PY=python
SCRIPT=src/egitim_crnn.py

ise_basla() {
  ad="$1"; shift
  if [ -f "sonuclar/${ad}_metrikler.csv" ]; then
    echo "$(date +%F_%T) skip $ad (finished)" >> $DURUM
    return
  fi
  echo "$(date +%F_%T) start $ad (gpu)" >> $DURUM
  $PY $SCRIPT "$@" --ad "$ad" --device cuda --devam > "sonuclar/${ad}.log" 2>&1
  echo "$(date +%F_%T) end $ad exit $?" >> $DURUM
}

PN="--model phasenet-stead --epok 40 --tekrar 3 --lr 1e-4 --pos-agirlik 5 --secim f1 --kaynaklar y2010,m40 --kaynak-eval y2010,m40"
CR="--epok 30 --tekrar 1 --pos-agirlik 20 --secim f1 --val-her 3 --val-adim 4 --kaynaklar y2010,m40 --kaynak-eval y2010,m40"

( ise_basla crnn_M3f_s1 $CR --seed 1; ise_basla crnn_M3f_s42 $CR --seed 42; ise_basla crnn_M3f_s2 $CR --seed 2 ) &
( ise_basla pn_M3f_s1 $PN --seed 1; ise_basla pn_M3f_s2 $PN --seed 2 ) &
wait
echo "$(date +%F_%T) gpu lanes done" >> $DURUM
