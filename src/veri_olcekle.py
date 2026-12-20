"""WP1: resumable scaling of the reference/waveform data (Turkey, 2020-2025).

Steps per event (all cached under veri/, so re-running skips finished work):
  1. USGS catalog -> veri/olay_katalogu.csv (Turkey bbox, M >= --min-mag).
  2. ISC ISF bulletin -> ISK/AFAD reference picks (reuses on_deneme.isc_okumalar).
  3. KOERI FDSN waveforms for stations with a reference pick (on_deneme.dalga_formu_indir).
Output: sonuclar/olcek_referans.csv (all picks), sonuclar/olcek_durum.csv (per event status).

Usage (project root):
    python src/veri_olcekle.py --max-olay 5 --butce-mb 3000
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402

KOK = od.KOK
VERI, SONUC = od.VERI, od.SONUC
os.chdir(KOK)
KATALOG = VERI / "olay_katalogu.csv"
REF = SONUC / "olcek_referans.csv"
DURUM = SONUC / "olcek_durum.csv"
BBOX = dict(minlatitude=35.5, maxlatitude=42.5, minlongitude=25.5, maxlongitude=45.0)


def katalog_indir(min_mag: float) -> pd.DataFrame:
    if KATALOG.exists():
        return pd.read_csv(KATALOG)
    kayit = []
    for yil in range(2020, 2026):
        url = (f"{od.USGS}?format=csv&starttime={yil}-01-01&endtime={yil + 1}-01-01"
               f"&minmagnitude={min_mag}&orderby=time-asc&limit=2000&"
               + "&".join(f"{k}={v}" for k, v in BBOX.items()))
        txt = od.http_get(url, timeout=120).decode()
        tmp = VERI / f"_usgs_{yil}.csv"
        tmp.write_text(txt)
        kayit.append(pd.read_csv(tmp))
        tmp.unlink()
    df = pd.concat(kayit, ignore_index=True)
    df = df[["id", "time", "latitude", "longitude", "depth", "mag", "place"]]
    df.columns = ["evid", "zaman", "enlem", "boylam", "derinlik_km", "M", "yer"]
    df.to_csv(KATALOG, index=False)
    return df


def dizin_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-mag", type=float, default=4.5)
    ap.add_argument("--max-olay", type=int, default=5, help="new events to process this run")
    ap.add_argument("--butce-mb", type=float, default=3000, help="stop when veri/ exceeds this")
    a = ap.parse_args()

    kat = katalog_indir(a.min_mag)
    print(f"catalog: {len(kat)} events")
    durum = pd.read_csv(DURUM) if DURUM.exists() else pd.DataFrame(
        columns=["evid", "durum", "n_okuma", "n_dalga"])
    bitti = set(durum.evid)
    refler = [pd.read_csv(REF)] if REF.exists() else []
    ko = od.ko_istasyonlari()
    islendi = 0
    for olay in kat.itertuples():
        if islendi >= a.max_olay or dizin_mb(VERI) > a.butce_mb:
            break
        if olay.evid in bitti:
            continue
        islendi += 1
        satir = {"evid": olay.evid, "durum": "ok", "n_okuma": 0, "n_dalga": 0}
        try:
            ev = {"evid": olay.evid, "zaman": UTCDateTime(olay.zaman), "enlem": olay.enlem,
                  "boylam": olay.boylam, "derinlik_km": olay.derinlik_km, "M": olay.M,
                  "yer": olay.yer}
            _, df = od.isc_okumalar(ev)
            if df.empty:
                satir["durum"] = "no_refs"
            else:
                df["evid"] = olay.evid
                df["zaman"] = df.zaman.map(str)
                satir["n_okuma"] = len(df)
                refler.append(df)
                for sta in sorted(set(df.istasyon) & set(ko.index)):
                    st = od.dalga_formu_indir(olay.evid, sta, UTCDateTime(olay.zaman))
                    satir["n_dalga"] += int(st is not None)
        except Exception as e:  # network/parse error: record, retry next run
            print("error", olay.evid, e)
            islendi -= 0
            continue
        durum = pd.concat([durum, pd.DataFrame([satir])], ignore_index=True)
        durum.to_csv(DURUM, index=False)
        if refler:
            pd.concat(refler, ignore_index=True).to_csv(REF, index=False)
        print(satir, time.strftime("%H:%M:%S"))
    print(f"done this run: {islendi}; total done: {len(durum)}/{len(kat)}; veri MB: {dizin_mb(VERI):.0f}")


if __name__ == "__main__":
    main()
