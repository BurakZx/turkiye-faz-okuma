"""False picks per hour on held-out pure-noise records (pre-event noise, veri/gurultu).

Models are run with their val-chosen per-phase thresholds. The noise records used for training with
`--gurultu 450` are the first 450 files in sorted order, so the remaining files are held out for all models.
NOTE: noise windows are not screened for small earthquakes, so counts are an upper bound on false alarms.

Usage (project root): python src/gurultu_yanlis_alarm.py
Output: sonuclar/gurultu_yanlis_alarm.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import on_deneme as od  # noqa: E402
from crnn_model import FazCRNN  # noqa: E402

os.chdir(od.KOK)
CRNN_NOISE_P, CRNN_NOISE_S = 0.30, 0.30  # val-chosen (crnn_v3_noise_metrikler.csv, coarse grid)
MODELLER = {  # name: (kind, checkpoint, thresholds)
    "CRNN-v3": ("crnn", "crnn_v3.pt", {"P": 0.45, "S": 0.35}),
    "FT-w5": ("pn", "pn_stead_ft_w5.pt", {"P": 0.20, "S": 0.10}),
    "FT-w5-coda": ("pn", "pn_stead_ft_w5_koda.pt", {"P": 0.15, "S": 0.10}),
    "FT-w5-noise": ("pn", "pn_stead_ft_w5_noise.pt", {"P": 0.15, "S": 0.10}),
    "CRNN-v3-noise": ("crnn", "crnn_v3_noise.pt", {"P": CRNN_NOISE_P, "S": CRNN_NOISE_S}),
}


def main() -> None:
    import seisbench.models as sbm
    tum = eg.gurultu_yukle(10 ** 6)
    tut = tum[450:]  # held out (training used the first 450 in the same sorted order)
    saat = sum(d["x"].shape[1] for d in tut) / eg.HZ / 3600
    print(f"held-out noise records: {len(tut)}, {saat:.1f} h", flush=True)
    t0 = UTCDateTime(0)
    satir = []
    for ad, (tur, dosya, esik) in MODELLER.items():
        m = FazCRNN() if tur == "crnn" else eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        m.load_state_dict(torch.load(eg.MODEL_DIR / dosya))
        m.eval()
        sayi = {"P": 0, "S": 0}
        for d in tut:
            pk = eg.cikarim(m, dict(d, sta="N", bas=t0), min(esik.values()))
            for f in sayi:
                sayi[f] += int((pk[(pk.faz == f)].p >= esik[f]).sum())
        satir.append({"model": ad, "kayit": len(tut), "saat": round(saat, 2),
                      "P_per_saat": round(sayi["P"] / saat, 1), "S_per_saat": round(sayi["S"] / saat, 1)})
        print(satir[-1], flush=True)
    # pretrained SeisBench models at their val-chosen thresholds (sonuclar/ci_valesik_esikler.csv)
    from obspy import read
    sec = pd.read_csv(od.SONUC / "ci_valesik_esikler.csv").set_index(["model", "faz"]).esik
    akislar = [read(str(d["dosya"])) for d in tut]
    for mimari, w in od.MODELLER:
        ad = f"{mimari}-{w}"
        m = getattr(sbm, mimari).from_pretrained(w)
        m.eval()
        sayi = {"P": 0, "S": 0}
        for st in akislar:
            c = m.classify(st.copy(), P_threshold=0.05, S_threshold=0.05)
            for p in c.picks:
                if p.peak_value >= sec[(ad, p.phase)]:
                    sayi[p.phase] += 1
        satir.append({"model": ad, "kayit": len(tut), "saat": round(saat, 2),
                      "P_per_saat": round(sayi["P"] / saat, 1), "S_per_saat": round(sayi["S"] / saat, 1)})
        print(satir[-1], flush=True)
    pd.DataFrame(satir).to_csv(od.SONUC / "gurultu_yanlis_alarm.csv", index=False)


if __name__ == "__main__":
    main()
