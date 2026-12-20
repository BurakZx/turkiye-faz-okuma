"""Pilot: network TU (AFAD national broadband, 11 stations) through the EIDA federator.

Counts reference picks (any agency) at TU station codes in the current reference table, downloads up to --n
event-station pairs into its own folder veri/tu_agi/, and measures availability, sampling rate and the STA/LTA onset
check. Output: sonuclar/tu_agi_pilot.csv, tu_agi_ozet.csv.

Usage (project root): python src/tu_agi_pilot.py --n 60
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402
from ikinci_kaynak_pilot import indir  # noqa: E402
from referans_qa_otomatik import kontrol  # noqa: E402

os.chdir(od.KOK)
TU = ["BALY", "AYDN", "BORA", "ANDN", "DIGO", "EPOS", "ERBA", "HAKT", "ILGA", "KELT", "KEMA"]
HEDEF = od.VERI / "tu_agi"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    HEDEF.mkdir(exist_ok=True)
    ref = pd.read_csv(od.SONUC / "olcek_referans.csv")
    tu = ref[ref.istasyon.isin(TU)]
    print("picks at TU station codes:", len(tu), tu.groupby(["ajans", "faz"]).size().to_dict(), flush=True)
    print("per station:", tu.groupby("istasyon").size().to_dict(), flush=True)
    kat = pd.read_csv(od.VERI / "olay_katalogu.csv").set_index("evid")
    cift = tu[["evid", "istasyon"]].drop_duplicates().sample(n=min(a.n, tu[["evid", "istasyon"]].drop_duplicates().shape[0]),
                                                            random_state=5)
    satir = []
    for c in cift.itertuples():
        st = indir("TU", c.istasyon, UTCDateTime(kat.loc[c.evid, "zaman"]), HEDEF / f"{c.evid}_TU.{c.istasyon}.mseed")
        for r in tu[(tu.evid == c.evid) & (tu.istasyon == c.istasyon)].itertuples():
            d = {"evid": c.evid, "istasyon": c.istasyon, "faz": r.faz, "ajans": r.ajans, "indirildi": st is not None,
                 "hz": None, "onset_ok": None}
            if st is not None:
                d["hz"] = st[0].stats.sampling_rate
                try:
                    res = kontrol(st, r.faz, UTCDateTime(r.zaman))
                except Exception:
                    res = None
                if res:
                    d["onset_ok"] = res[0] >= (3.0 if r.faz == "P" else 2.0)
            satir.append(d)
    d = pd.DataFrame(satir)
    d.to_csv(od.SONUC / "tu_agi_pilot.csv", index=False)
    o = d.groupby(["ajans", "faz"]).agg(picks=("faz", "size"), indirildi=("indirildi", "mean"),
                                         onset_ok=("onset_ok", lambda x: x.dropna().astype(float).mean()),
                                         hz=("hz", "median")).round(3)
    o.to_csv(od.SONUC / "tu_agi_ozet.csv")
    print(o)


if __name__ == "__main__":
    main()
