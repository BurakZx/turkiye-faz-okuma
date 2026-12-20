"""False picks per hour on pure-noise records for the FINAL frozen models (same protocol as gurultu_yanlis_alarm.py),
plus a screened variant.

Models: 6 untrained SeisBench models, PhaseNet fine-tuned M3f seeds 42/1/2 (`pn_M3f`, `pn_M3f_s1`, `pn_M3f_s2`) and
CRNN M3f seeds 42/1/2, each at its validation-chosen per-phase thresholds (sonuclar/final_esikler.json).
Record sets: (a) the 249 held-out records of the earlier protocol (comparable with gurultu_yanlis_alarm.csv),
(b) all 699 pre-event noise records (the final M3f models were trained WITHOUT noise records).
Screening: the records are 300 s before an event and may contain real (small, aftershock) earthquakes, which would be
counted as false alarms. A record is flagged as "contaminated" when at least 3 of the 6 untrained models give a pick with
probability >= 0.5 in it; the rule uses only the untrained models (independent of the final models) and no test data.
Rates are given for all records and for the non-flagged ("clean") records.
Output: sonuclar/gurultu_yanlis_alarm_final.csv (per model and set), gurultu_yanlis_alarm_final_grup.csv (mean over seeds),
        gurultu_kirli_kayitlar.csv (flagged records).
Usage: gpu-lock python src/gurultu_final.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import final_2026 as fe  # noqa: E402
import on_deneme as od  # noqa: E402

os.chdir(od.KOK)
sec = json.loads((od.SONUC / "final_esikler.json").read_text())
tum = eg.gurultu_yukle(10 ** 6)
n = len(tum)
alt249 = np.zeros(n, dtype=bool)
alt249[450:] = True  # same subset as the earlier protocol
t0 = UTCDateTime(0)
sayim = {}   # model -> (P counts per record, S counts per record)
guclu = {}   # model -> bool per record (strong pick p >= 0.5)
for ad, (grp, kind, ref) in fe.model_listesi().items():
    m = fe.yukle(kind, ref)
    P, S, G = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    for i, d in enumerate(tum):
        pk = fe.tahmin(kind, m, dict(d, sta="N", bas=t0), min(sec[ad].values()))
        P[i] = int(((pk.faz == "P") & (pk.p >= sec[ad]["P"])).sum())
        S[i] = int(((pk.faz == "S") & (pk.p >= sec[ad]["S"])).sum())
        G[i] = bool((pk.p >= 0.5).any()) if kind == "sb" else False
    sayim[ad], guclu[ad] = (P, S), G
    print("done", ad, flush=True)
sb = [a for a, v in fe.model_listesi().items() if v[1] == "sb"]
kirli = np.sum([guclu[a] for a in sb], axis=0) >= 3
dosyalar = [d["dosya"].name for d in tum]
pd.DataFrame({"dosya": dosyalar, "kirli": kirli, "ilk450_egitim_alt_kume_disi": alt249}).to_csv(
    od.SONUC / "gurultu_kirli_kayitlar.csv", index=False)
saat = np.array([d["x"].shape[1] / eg.HZ / 3600 for d in tum])
kumeler = {"249 kayit (onceki protokol)": alt249, "699 kayit (tumu)": np.ones(n, bool),
           "249 kayit, temizlenmis": alt249 & ~kirli, "699 kayit, temizlenmis": ~kirli}
satir = []
for ad, (grp, kind, ref) in fe.model_listesi().items():
    P, S = sayim[ad]
    for kume, mask in kumeler.items():
        h = saat[mask].sum()
        satir.append({"model": ad, "grup": grp, "kume": kume, "kayit": int(mask.sum()), "saat": round(h, 2),
                      "P_per_saat": round(P[mask].sum() / h, 2), "S_per_saat": round(S[mask].sum() / h, 2)})
d = pd.DataFrame(satir)
d.to_csv(od.SONUC / "gurultu_yanlis_alarm_final.csv", index=False)
g = d.groupby(["grup", "kume"]).agg(model_sayisi=("model", "size"), saat=("saat", "first"),
                                    P_per_saat=("P_per_saat", "mean"), S_per_saat=("S_per_saat", "mean")).round(2)
g.reset_index().to_csv(od.SONUC / "gurultu_yanlis_alarm_final_grup.csv", index=False)
print("flagged contaminated records:", int(kirli.sum()), "of", n)
print(g.to_string())
