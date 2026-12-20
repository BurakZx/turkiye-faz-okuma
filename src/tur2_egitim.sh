#!/bin/bash
# Round 2 training queue (one GPU job at a time, inside one gpu-lock). Checkpoints selected by validation F1 on half V1 only.
# Start: nohup gpu-lock bash src/tur2_egitim.sh > /dev/null 2>&1 &     Status: sonuclar/tur2/durum.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
DURUM=sonuclar/tur2/durum.txt
PY=python
SCRIPT=src/egitim_crnn.py
ise_basla() {
  ad="$1"; shift
  if [ -f "sonuclar/${ad}_metrikler.csv" ]; then echo "$(date +%F_%T) skip $ad" >> $DURUM; return; fi
  echo "$(date +%F_%T) start $ad" >> $DURUM
  $PY $SCRIPT "$@" --ad "$ad" --device cuda --devam --val-yarim V1 > "sonuclar/${ad}.log" 2>&1
  echo "$(date +%F_%T) end $ad exit $?" >> $DURUM
}
SRC="--kaynaklar y2010,m40 --kaynak-eval y2010,m40 --secim f1"
PN="--epok 30 --tekrar 3 --pos-agirlik 5 --seed 42"
CR="--epok 30 --tekrar 1 --pos-agirlik 20 --val-her 3 --val-adim 2 --seed 42"
for job in "$@"; do
  case $job in
    A) ise_basla t2_pn_inst_lr3_d2 --model phasenet-instance --lr 3e-5 --dondur 2 $PN $SRC ;;
    B) ise_basla t2_pn_stead_lr3_d2 --model phasenet-stead --lr 3e-5 --dondur 2 $PN $SRC ;;
    C) ise_basla t2_pn_stead_ws3 --model phasenet-stead --lr 1e-4 --w-s 3 $PN $SRC ;;
    D) ise_basla t2_crnn_ws3_aug --aug 1 --w-s 3 $CR $SRC ;;
    E) ise_basla t2_crnn_aug --aug 1 $CR $SRC ;;
    F) ise_basla t2_crnn_ws3 --w-s 3 $CR $SRC ;;
    G) ise_basla t2_crnn_ws5 --w-s 5 $CR $SRC ;;
    H) ise_basla t2_crnn_ws3_lam2 --w-s 3 --lam 0.2 $CR $SRC ;;
    I) ise_basla t2_crnn_ws3_pos40 --w-s 3 --pos-agirlik 40 ${CR/--pos-agirlik 20/} $SRC ;;
    J) ise_basla t2_crnn_ws3_long --w-s 3 ${CR/--epok 30/--epok 60 --sabir 12} $SRC ;;
    K) ise_basla t2_crnn_ws3_s1 --w-s 3 ${CR/--seed 42/--seed 1} $SRC ;;
    L) ise_basla t2_crnn_ws3_s2 --w-s 3 ${CR/--seed 42/--seed 2} $SRC ;;
  esac
done
