"""Pilot: ISK-reported picks at stations that are not in the KO network list. Where are they served?

For the station codes of these picks, ask the KOERI EIDA service (all networks) and the EIDA federator for
station metadata (small requests), then try one small dataselect per found station for a real event.
Output: sonuclar/isk_digeri_istasyon.csv (code, picks, network, lat, lon, source, waveform_ok).

Usage (project root): python src/isk_digeri_istasyon.py
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime, read

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402

os.chdir(od.KOK)
KOERI = od.KOERI
FED = "https://federator.orfeus-eu.org/fdsnws"


def istasyon_sorgu(taban: str, kodlar: list[str]) -> pd.DataFrame:
    url = f"{taban}/station/1/query?station={','.join(kodlar)}&level=station&format=text"
    try:
        txt = od.http_get(url, timeout=60).decode()
    except Exception as e:  # 204 / network errors give nothing
        print("station query failed", taban, str(e)[:80])
        return pd.DataFrame()
    if not txt.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(txt), sep="|")
    df.columns = [c.strip("# ").strip() for c in df.columns]
    return df


def main() -> None:
    ref = pd.read_csv(od.SONUC / "olcek_referans.csv")
    ko = pd.read_csv(od.VERI / "ko_istasyonlar.txt", sep="|")
    ko.columns = [c.strip("# ").strip() for c in ko.columns]
    isk = ref[(ref.ajans == "ISK") & ~ref.istasyon.isin(set(ko.Station))]
    sayi = isk.groupby("istasyon").size().sort_values(ascending=False)
    print(f"ISK picks at non-KO stations: {len(isk)}, stations: {len(sayi)}, top: {sayi.head(10).to_dict()}")
    kodlar = list(sayi.index)
    bulunan = []
    for ad, taban in (("koeri-all", KOERI), ("federator", FED)):
        for i in range(0, len(kodlar), 40):
            df = istasyon_sorgu(taban, kodlar[i:i + 40])
            if len(df):
                bulunan.append(df.assign(kaynak=ad))
    if not bulunan:
        print("no station metadata found in KOERI (all networks) or the federator")
        pd.DataFrame({"istasyon": kodlar, "picks": sayi.values}).to_csv(
            od.SONUC / "isk_digeri_istasyon.csv", index=False)
        return
    b = pd.concat(bulunan).drop_duplicates(["Network", "Station", "kaynak"])
    b["picks"] = b.Station.map(sayi)
    print(b.groupby(["kaynak", "Network"]).agg(stations=("Station", "nunique"), picks=("picks", "sum")))
    b.to_csv(od.SONUC / "isk_digeri_istasyon.csv", index=False)
    print(f"stations found: {b.Station.nunique()} of {len(kodlar)}; picks covered: "
          f"{int(b.drop_duplicates('Station').picks.sum())} of {len(isk)}")


if __name__ == "__main__":
    main()
