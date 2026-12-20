"""CPU vs GPU: same checkpoint -> same predictions (tolerance), and time per training batch / inference.

Run with the CUDA venv (through gpu-lock):  gpu-lock python src/cihaz_karsilastirma.py
Output: sonuclar/cihaz_karsilastirma.csv (timing) and printed prediction differences.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
from crnn_model import BilesikKayip, FazCRNN  # noqa: E402


def senkron(c):
    if c.type == "cuda":
        torch.cuda.synchronize()


def yeni_model(ad, cihaz):
    torch.manual_seed(0)
    if ad == "CRNN":
        m = FazCRNN()
    else:
        import seisbench.models as sbm
        m = eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
    return m.to(cihaz)


def egitim_suresi(ad, cihaz, items, n=30, parti=32):
    m = yeni_model(ad, cihaz)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    kayip = BilesikKayip(lam=0.1, pos_agirlik=20.0 if ad == "CRNN" else 5.0)
    rng = np.random.default_rng(0)
    sure = []
    for i in range(n + 3):
        idx = [(i * parti + j) % len(items) for j in range(parti)]
        x, h, tp, ts = (t.to(cihaz) for t in eg.parti(items, idx, rng))
        senkron(cihaz)
        t0 = time.perf_counter()
        k = kayip(m(x), h, tp, ts, epok=10)
        opt.zero_grad()
        k.backward()
        opt.step()
        senkron(cihaz)
        if i >= 3:  # 3 warm-up batches
            sure.append(time.perf_counter() - t0)
    tepe = torch.cuda.max_memory_allocated() / 1e6 if cihaz.type == "cuda" else float("nan")
    return float(np.mean(sure)), tepe


def cikarim_suresi(ad, cihaz, items):
    m = yeni_model(ad, cihaz)
    eg.cikarim(m, items[0], 0.3)  # warm-up
    senkron(cihaz)
    t0 = time.perf_counter()
    for d in items:
        eg.cikarim(m, d, 0.3)
    senkron(cihaz)
    return (time.perf_counter() - t0) / len(items)


def main() -> None:
    items = eg.izleri_yukle("val")[:64]
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    # 1) same checkpoint, same predictions
    for ad, ck in (("CRNN", "crnn_v3.pt"), ("PhaseNet", "pn_M3f.pt")):
        m_c, m_g = yeni_model(ad, cpu), yeni_model(ad, gpu)
        sd = torch.load(eg.MODEL_DIR / ck, map_location="cpu")
        m_c.load_state_dict(sd)
        m_g.load_state_dict(sd)
        m_c.eval()
        m_g.eval()
        rng = np.random.default_rng(1)
        x = torch.stack([eg.pencere(d, rng)[0] for d in items[:16]])
        with torch.no_grad():
            pc, pg = m_c(x), m_g(x.to(gpu)).cpu()
        fark = float((pc - pg).abs().max())
        eslesen, toplam = 0, 0
        for d in items[:24]:
            a, b = eg.cikarim(m_c, d, 0.3), eg.cikarim(m_g, d, 0.3)
            toplam += 1
            same = len(a) == len(b) and (len(a) == 0 or
                                          (a.faz.values == b.faz.values).all() and
                                          np.abs(a.zaman.map(float).values - b.zaman.map(float).values).max() < 0.011)
            eslesen += int(same)
        print(f"{ad} ({ck}): max |p_cpu - p_gpu| = {fark:.2e}; identical picks (<=0.01 s) on {eslesen}/{toplam} traces",
              flush=True)
    # 2) timing
    satir = []
    for ad in ("CRNN", "PhaseNet"):
        for cihaz in (cpu, gpu):
            sure, bellek = egitim_suresi(ad, cihaz, items)
            ci = cikarim_suresi(ad, cihaz, items[:32])
            satir.append({"model": ad, "cihaz": cihaz.type, "egitim_s_per_batch32": round(sure, 4),
                          "cikarim_s_per_iz": round(ci, 4), "gpu_bellek_MB": round(bellek, 0)})
            print(satir[-1], flush=True)
    d = pd.DataFrame(satir)
    d.to_csv(eg.SONUC / "cihaz_karsilastirma.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
