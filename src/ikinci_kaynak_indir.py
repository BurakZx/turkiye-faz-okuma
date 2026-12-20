"""Full download of the second source (EIDA federator) for ISK picks at the networks selected by the pilot.

Resumable (cache veri/ikinci_kaynak/{evid}_{net}.{sta}.mseed; empty file = not available). The current
KOERI dataset is not touched. Networks default to HL, GE, HT (pilot: 75-100% success, 100 Hz); MN (20 Hz, 50%)
and XY (0%) are left out.
Output: sonuclar/ikinci_kaynak_durum.csv (per event-station pair: available yes/no, file size).

Usage (project root): python src/ikinci_kaynak_indir.py --net HL,GE,HT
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
from ikinci_kaynak_pilot import HEDEF, indir  # noqa: E402

os.chdir(od.KOK)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="HL,GE,HT")
    a = ap.parse_args()
    aglar = set(a.net.split(","))
    HEDEF.mkdir(exist_ok=True)
    meta = pd.read_csv(od.SONUC / "isk_digeri_istasyon.csv")
    meta = meta[(meta.kaynak == "federator") & meta.Network.isin(aglar)].drop_duplicates("Station")
    ag = meta.set_index("Station").Network.to_dict()
    ref = pd.read_csv(od.SONUC / "olcek_referans.csv")
    kat = pd.read_csv(od.VERI / "olay_katalogu.csv").set_index("evid")
    isk = ref[(ref.ajans == "ISK") & ref.istasyon.isin(ag)]
    cift = isk[["evid", "istasyon"]].drop_duplicates()
    print(f"pairs to fetch: {len(cift)} ({len(isk)} picks), networks {sorted(aglar)}", flush=True)
    satir = []
    for i, c in enumerate(cift.itertuples()):
        net = ag[c.istasyon]
        f = HEDEF / f"{c.evid}_{net}.{c.istasyon}.mseed"
        st = indir(net, c.istasyon, UTCDateTime(kat.loc[c.evid, "zaman"]), f)
        satir.append({"evid": c.evid, "net": net, "istasyon": c.istasyon, "var": st is not None,
                      "bayt": f.stat().st_size if f.exists() else 0})
        if i % 50 == 0:
            print(i, len(cift), flush=True)
            pd.DataFrame(satir).to_csv(od.SONUC / "ikinci_kaynak_durum.csv", index=False)
    d = pd.DataFrame(satir)
    d.to_csv(od.SONUC / "ikinci_kaynak_durum.csv", index=False)
    print(d.groupby("net").agg(pairs=("var", "size"), available=("var", "mean"), MB=("bayt", lambda x: x.sum() / 1e6)))


if __name__ == "__main__":
    main()
