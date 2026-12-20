"""Where does a GPU training epoch spend its time? Window building vs GPU step vs validation F1 (CPU matching).

Usage: OMP_NUM_THREADS=2 gpu-lock python src/profil_epoche.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
from crnn_model import BilesikKayip, FazCRNN  # noqa: E402

torch.set_num_threads(2)
cihaz = torch.device("cuda")
items = eg.izleri_yukle("val")[:200]
m = FazCRNN().to(cihaz)
opt = torch.optim.Adam(m.parameters(), lr=1e-4)
kayip = BilesikKayip(lam=0.1, pos_agirlik=20.0)
rng = np.random.default_rng(0)
t_pencere = t_gpu = 0.0
n = 40
for i in range(n):
    idx = [(i * 32 + j) % len(items) for j in range(32)]
    t0 = time.perf_counter()
    b = eg.parti(items, idx, rng)
    t1 = time.perf_counter()
    x, h, tp, ts = (t.to(cihaz) for t in b)
    k = kayip(m(x), h, tp, ts, epok=10)
    opt.zero_grad(); k.backward(); opt.step()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    t_pencere += t1 - t0
    t_gpu += t2 - t1
print(f"per batch of 32: window building {t_pencere / n:.3f} s, GPU step {t_gpu / n:.3f} s "
      f"=> per epoch of 4,362 windows (137 batches): building {t_pencere / n * 137:.1f} s, GPU {t_gpu / n * 137:.1f} s")
t0 = time.perf_counter()
sk, b = eg.val_f1(m, items[:60])
t1 = time.perf_counter()
print(f"val_f1 on 60 items: {t1 - t0:.1f} s total (inference + matching); per item {(t1 - t0) / 60:.2f} s")
t0 = time.perf_counter()
for d in items[:60]:
    eg.cikarim(m, d, 0.03)
t1 = time.perf_counter()
print(f"cikarim only on 60 items: {t1 - t0:.1f} s")
