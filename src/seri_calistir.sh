#!/bin/bash
# Sequential, resumable seed runs on CPU (same recipes as the seed-42 runs). Detached start from the project root:
#   nohup bash src/seri_calistir.sh > sonuclar/seri_calistir.log 2>&1 &
# Waits for the running crnn_M3f_s42 training (PID in $1, optional) before starting. Each job resumes from
# modeller/<ad>_devam.pt when it exists (--devam), so killing and restarting this script continues the work.
# Status: sonuclar/seri_durum.txt (one line per finished or started job).

DURUM=sonuclar/seri_durum.txt
PY=python
SCRIPT=src/egitim_crnn.py

if [ -n "$1" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

ise_basla() {  # name, then arguments of egitim_crnn.py
  ad="$1"; shift
  if [ -f "sonuclar/${ad}_metrikler.csv" ]; then
    echo "$(date +%F_%T) skip $ad (finished)" >> $DURUM
    return
  fi
  echo "$(date +%F_%T) start $ad" >> $DURUM
  $PY $SCRIPT "$@" --ad "$ad" --devam > "sonuclar/${ad}.log" 2>&1
  echo "$(date +%F_%T) end $ad exit $?" >> $DURUM
}

PN="--model phasenet-stead --epok 40 --tekrar 3 --lr 1e-4 --pos-agirlik 5 --secim f1 --kaynaklar y2010,m40 --kaynak-eval y2010,m40"
CR="--epok 30 --tekrar 1 --pos-agirlik 20 --secim f1 --val-her 3 --val-adim 4 --kaynaklar y2010,m40 --kaynak-eval y2010,m40"

ise_basla pn_M3f_s1 $PN --seed 1
ise_basla pn_M3f_s2 $PN --seed 2
ise_basla crnn_M3f_s1 $CR --seed 1
ise_basla crnn_M3f_s2 $CR --seed 2
echo "$(date +%F_%T) all done" >> $DURUM
