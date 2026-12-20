#!/bin/bash
# Round 3 training queue (one GPU job at a time inside one gpu-lock). Checkpoints selected by validation F1 on half V1 only.
# Start: gpu-lock bash src/tur3_egitim.sh JOB ...     Status: sonuclar/tur3/durum.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
DURUM=sonuclar/tur3/durum.txt
PY=python
SCRIPT=src/egitim_crnn.py
mkdir -p sonuclar/tur3
ise_basla() {
  ad="$1"; shift
  if [ -f "sonuclar/${ad}_metrikler.csv" ]; then echo "$(date +%F_%T) skip $ad" >> $DURUM; return; fi
  echo "$(date +%F_%T) start $ad" >> $DURUM
  $PY $SCRIPT "$@" --ad "$ad" --device cuda --devam --val-yarim V1 > "sonuclar/${ad}.log" 2>&1
  echo "$(date +%F_%T) end $ad exit $?" >> $DURUM
}
SRC="--kaynaklar y2010,m40 --kaynak-eval y2010,m40 --secim f1"
CR="--epok 30 --tekrar 1 --pos-agirlik 20 --val-her 3 --val-adim 2 --seed 42 --w-s 3"
ST="--stead-npz veri/stead_parca/parca.npz"
for job in "$@"; do
  case $job in
    P1) ise_basla t3_stead_pre $ST --stead-n 20000 --sadece-stead --epok 10 --tekrar 1 --pos-agirlik 20 --val-her 2 --val-adim 2 --seed 42 --w-s 3 $SRC ;;
    P2) ise_basla t3_stead_ft --baslangic t3_stead_pre $CR $SRC ;;
    D1) ise_basla t3_damit --ogretmen S3x3+FT3+PN-stead --alpha 0.5 --damit-rastgele 0.3 $CR $SRC ;;
    D2) ise_basla t3_damit_a0 --ogretmen S3x3+FT3+PN-stead --alpha 0.0 --damit-rastgele 0.5 $CR $SRC ;;
    S1) ise_basla t3_damit_s1 --ogretmen S3x3+FT3+PN-stead --alpha 0.5 --damit-rastgele 0.3 ${CR/--seed 42/--seed 1} $SRC ;;
    S2) ise_basla t3_damit_s2 --ogretmen S3x3+FT3+PN-stead --alpha 0.5 --damit-rastgele 0.3 ${CR/--seed 42/--seed 2} $SRC ;;
    E1) ise_basla t3_damit_a0_s1 --ogretmen S3x3+FT3+PN-stead --alpha 0.0 --damit-rastgele 0.5 ${CR/--seed 42/--seed 1} $SRC ;;
    E2) ise_basla t3_damit_a0_s2 --ogretmen S3x3+FT3+PN-stead --alpha 0.0 --damit-rastgele 0.5 ${CR/--seed 42/--seed 2} $SRC ;;
    E3) ise_basla t3_damit_a0_r8 --ogretmen S3x3+FT3+PN-stead --alpha 0.0 --damit-rastgele 0.8 $CR $SRC ;;
    E4) ise_basla t3_damit_a2 --ogretmen S3x3+FT3+PN-stead --alpha 0.2 --damit-rastgele 0.5 $CR $SRC ;;
    F1) ise_basla t3_damit_e5 --ogretmen S3x3+FT3+PN-stead+PN-instance --alpha 0.0 --damit-rastgele 0.5 $CR $SRC ;;
    F2) ise_basla t3_damit_e5_s1 --ogretmen S3x3+FT3+PN-stead+PN-instance --alpha 0.0 --damit-rastgele 0.5 ${CR/--seed 42/--seed 1} $SRC ;;
    F3) ise_basla t3_damit_e5_s2 --ogretmen S3x3+FT3+PN-stead+PN-instance --alpha 0.0 --damit-rastgele 0.5 ${CR/--seed 42/--seed 2} $SRC ;;
  esac
done
