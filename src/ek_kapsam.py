"""Coverage summary of the additional KOERI event sets (ek_<label>_*.csv): events, picks, P/S, waveforms, split.

Usage (project root): python src/ek_kapsam.py
Output: sonuclar/ek_kapsam.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SONUC = Path(__file__).resolve().parents[1] / "sonuclar"
VERI = Path(__file__).resolve().parents[1] / "veri"
satir = []
for kf in sorted(SONUC.glob("ek_*_katalog.csv")):
    et = kf.name[3:-12]
    kat = pd.read_csv(kf)
    if not list(SONUC.glob(f"ek_{et}*_referans.csv")):
        continue  # no event processed yet
    durum = pd.concat([pd.read_csv(f) for f in SONUC.glob(f"ek_{et}*_durum.csv")], ignore_index=True)
    durum = durum.drop_duplicates("evid")
    ref = pd.concat([pd.read_csv(f) for f in SONUC.glob(f"ek_{et}*_referans.csv")], ignore_index=True)
    ref = ref.drop_duplicates(["evid", "istasyon", "faz"])
    mseed = VERI / f"koeri_ek_{et}" / "mseed"
    var = {f.stem for f in mseed.glob("*.mseed") if f.stat().st_size > 0}
    ref["dalga"] = [f"{e}_{s}" in var for e, s in zip(ref.evid, ref.istasyon)]
    ref = ref.merge(kat[["evid", "bolme"]], on="evid", how="left")
    for b in ["ALL", "train", "val", "final_test"]:
        r = ref if b == "ALL" else ref[ref.bolme == b]
        satir.append({"set": et, "bolme": b, "olay_katalog": len(kat) if b == "ALL" else int((kat.bolme == b).sum()),
                      "olay_islendi": int(durum.evid.isin(r.evid).sum()) if b != "ALL" else len(durum),
                      "okuma": len(r), "P": int((r.faz == "P").sum()), "S": int((r.faz == "S").sum()),
                      "dalgali_P": int(((r.faz == "P") & r.dalga).sum()), "dalgali_S": int(((r.faz == "S") & r.dalga).sum())})
d = pd.DataFrame(satir)
d.to_csv(SONUC / "ek_kapsam.csv", index=False)
print(d.to_string(index=False))
