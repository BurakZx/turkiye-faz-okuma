"""Error analysis on VALIDATION data (old, 2010-2019 and M 4.0-4.5 validation sets; never the 2026 set):
recall (found / reference) by station distance, event magnitude and signal-to-noise ratio, for the final models
(CRNN M3f, fine-tuned PhaseNet M3f: three seeds each, pooled) and untrained PhaseNet-stead, at validation-chosen
thresholds (sonuclar/final_esikler.json).

SNR of a reference pick = RMS of the 2 s after the pick / RMS of the 5 s before it (band-pass 1-10 Hz; vertical
component for P, horizontal vector sum for S). Bins: SNR < 2, 2-4, 4-8, > 8.
Output: sonuclar/hata_analizi.csv (per reference pick and model: found yes/no + features),
        sonuclar/hata_analizi_ozet.csv (recall per bin and model group).
Usage: gpu-lock python src/hata_analizi.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import final_2026 as fe  # noqa: E402
import on_deneme as od  # noqa: E402

os.chdir(od.KOK)
sec = json.loads((od.SONUC / "final_esikler.json").read_text())
SOS = butter(4, [1, 10], btype="band", fs=eg.HZ, output="sos")
buyukluk = {}
for f in ["olay_katalogu.csv"]:
    k = pd.read_csv(od.VERI / f)
    buyukluk |= dict(zip(k.evid, k.M))
for e in ("y2010", "m40"):
    k = pd.read_csv(od.SONUC / f"ek_{e}_katalog.csv")
    buyukluk |= dict(zip(k.evid, k.M))


def snr(d, faz, t):
    x = d["x"]
    i = int(round((t - d["bas"]) * eg.HZ))
    if faz == "P":
        s = sosfiltfilt(SOS, x[0].astype(float))
    else:
        s = np.sqrt(sosfiltfilt(SOS, x[1].astype(float)) ** 2 + sosfiltfilt(SOS, x[2].astype(float)) ** 2)
    on, son = s[max(0, i - int(5 * eg.HZ)):max(0, i)], s[i:i + int(2 * eg.HZ)]
    if len(on) < 100 or len(son) < 50:
        return np.nan
    return float(np.sqrt((son ** 2).mean()) / (np.sqrt((on ** 2).mean()) + 1e-12))


val = eg.izleri_yukle("val") + eg.izleri_ek("y2010", "val") + eg.izleri_ek("m40", "val")
print("validation items:", len(val), flush=True)
modeller = [m for m in fe.model_listesi() if m.startswith(("CRNN-M3f", "FT-M3f")) or m == "PhaseNet-stead"]
satir = []
for ad in modeller:
    grp, kind, ref = fe.model_listesi()[ad]
    m = fe.yukle(kind, ref)
    for ev in sorted({d["evid"] for d in val}):
        g = [d for d in val if d["evid"] == ev]
        pk = pd.concat([fe.tahmin(kind, m, d, min(sec[ad].values())) for d in g], ignore_index=True)
        pk = pk[pd.Series([(r.p >= sec[ad][r.faz]) for r in pk.itertuples()], index=pk.index, dtype=bool)]
        for d in g:
            r = d["ref"].reset_index(drop=True)
            kay, _ = od.eslestir_hizli(r, pk[pk.istasyon == d["sta"]])
            for (_, rr), kk in zip(r.iterrows(), kay):
                satir.append({"model": ad, "grup": grp, "evid": ev, "istasyon": d["sta"], "faz": rr.faz,
                              "uzaklik_km": rr.uzaklik_km, "M": buyukluk.get(ev, np.nan),
                              "snr": snr(d, rr.faz, rr.zaman), "bulundu": bool(kk["tp"])})
    print("done", ad, flush=True)
df = pd.DataFrame(satir)
df.to_csv(od.SONUC / "hata_analizi.csv", index=False)
df["mesafe"] = pd.cut(df.uzaklik_km, [0, 50, 100, 150, 400], labels=["0-50", "50-100", "100-150", "150+"])
df["buyukluk"] = pd.cut(df.M, [0, 4.5, 5.0, 10], labels=["<4,5", "4,5-5,0", ">5,0"], right=False)
df["snr_sinif"] = pd.cut(df.snr, [0, 2, 4, 8, 1e9], labels=["<2", "2-4", "4-8", ">8"])
ozet = []
for oz in ("mesafe", "buyukluk", "snr_sinif"):
    t = df.groupby(["grup", "faz", oz], observed=True).agg(referans=("bulundu", "size"), bulunan=("bulundu", "sum")).reset_index()
    t["duyarlilik"] = (t.bulunan / t.referans).round(3)
    t = t.rename(columns={oz: "sinif"}).assign(olcut=oz)
    ozet.append(t)
pd.concat(ozet).to_csv(od.SONUC / "hata_analizi_ozet.csv", index=False)
print(pd.concat(ozet).to_string(index=False))
