"""Candidate (e): additional KOERI events (other years / lower magnitudes) with ISC reference picks.

Same pipeline as veri_olcekle.py (USGS catalog -> ISC ISF reference picks of ISK/AFAD -> KOERI waveforms) but
every set goes to its OWN folder veri/koeri_ek_<etiket>/ and own tables, with a `kaynak` column; the current dataset
is never touched. The split of the new events is fixed BEFORE any download or training by a hash of the event id:
30% final_test (untouched final test set), 10% val, 60% train.

Usage (project root):
  python src/veri_olcekle_ek.py --etiket y2010 --bas 2010-01-01 --son 2020-01-01 \
      --mmin 4.5 --mmax 9.9 --max-olay 150
Outputs: sonuclar/ek_<etiket>_{katalog,durum,referans}.csv (resumable; rerun to continue).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402

KOK, SONUC = od.KOK, od.SONUC
os.chdir(KOK)
BBOX = dict(minlatitude=35.5, maxlatitude=42.5, minlongitude=25.5, maxlongitude=45.0)


def bolme_ata(evid: str) -> str:
    h = int(hashlib.md5(evid.encode()).hexdigest()[:8], 16) % 100
    return "final_test" if h < 30 else ("val" if h < 40 else "train")


HEPSI_TEST = False  # --hepsi-test: every event of the set is final_test (pristine, never used for training)


def katalog(etiket, bas, son, mmin, mmax):
    f = SONUC / f"ek_{etiket}_katalog.csv"
    if f.exists():
        return pd.read_csv(f)
    parcalar = []
    y0, y1 = int(bas[:4]), int(son[:4]) + (0 if son.endswith("-01-01") else 1)
    for y in range(y0, y1):
        b, s = max(bas, f"{y}-01-01"), min(son, f"{y + 1}-01-01")
        url = (f"{od.USGS}?format=csv&starttime={b}&endtime={s}&minmagnitude={mmin}&maxmagnitude={mmax}"
               f"&orderby=time-asc&limit=5000&" + "&".join(f"{k}={v}" for k, v in BBOX.items()))
        parcalar.append(pd.read_csv(io.StringIO(od.http_get(url, timeout=120).decode())))
    df = pd.concat(parcalar, ignore_index=True)[["id", "time", "latitude", "longitude", "depth", "mag", "place"]]
    df.columns = ["evid", "zaman", "enlem", "boylam", "derinlik_km", "M", "yer"]
    df["bolme"] = "final_test" if HEPSI_TEST else df.evid.map(bolme_ata)
    df["kaynak"] = f"koeri_ek_{etiket}"
    df.to_csv(f, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiket", required=True)
    ap.add_argument("--bas", required=True)
    ap.add_argument("--son", required=True)
    ap.add_argument("--mmin", type=float, default=4.5)
    ap.add_argument("--mmax", type=float, default=9.9)
    ap.add_argument("--max-olay", type=int, default=100)
    ap.add_argument("--butce-mb", type=float, default=8000)
    ap.add_argument("--shard", type=int, default=0, help="shard index (parallel runs, own status files)")
    ap.add_argument("--nshard", type=int, default=1, help="number of shards; 1 = no sharding")
    ap.add_argument("--hepsi-test", action="store_true", help="all events final_test (pristine set)")
    a = ap.parse_args()
    global HEPSI_TEST
    HEPSI_TEST = a.hepsi_test

    kat = katalog(a.etiket, a.bas, a.son, a.mmin, a.mmax)
    print(f"catalog {a.etiket}: {len(kat)} events; split {kat.bolme.value_counts().to_dict()}", flush=True)
    kok_dir = od.VERI.parent / "veri" / f"koeri_ek_{a.etiket}"
    for d in ("isc", "mseed"):
        (kok_dir / d).mkdir(parents=True, exist_ok=True)
    if not (kok_dir / "ko_istasyonlar.txt").exists() and (od.VERI / "ko_istasyonlar.txt").exists():
        shutil.copy(od.VERI / "ko_istasyonlar.txt", kok_dir / "ko_istasyonlar.txt")
    od.VERI = kok_dir  # pipeline functions write caches below this folder only
    sfx = f"_s{a.shard}" if a.nshard > 1 else ""
    durum_f, ref_f = SONUC / f"ek_{a.etiket}{sfx}_durum.csv", SONUC / f"ek_{a.etiket}{sfx}_referans.csv"
    durum = pd.read_csv(durum_f) if durum_f.exists() else pd.DataFrame(columns=["evid", "durum", "n_okuma", "n_dalga"])
    bitti = set(durum.evid)
    for f in SONUC.glob(f"ek_{a.etiket}*_durum.csv"):  # events finished by the main run or other shards
        bitti |= set(pd.read_csv(f).evid)
    if a.nshard > 1:
        kat = kat.iloc[a.shard::a.nshard]
    refler = [pd.read_csv(ref_f)] if ref_f.exists() else []
    ko = od.ko_istasyonlari()
    islendi = 0
    for o in kat.itertuples():
        if islendi >= a.max_olay or sum(f.stat().st_size for f in kok_dir.rglob("*") if f.is_file()) / 1e6 > a.butce_mb:
            break
        if o.evid in bitti:
            continue
        satir = {"evid": o.evid, "durum": "ok", "n_okuma": 0, "n_dalga": 0}
        try:
            ev = {"evid": o.evid, "zaman": UTCDateTime(o.zaman), "enlem": o.enlem, "boylam": o.boylam,
                  "derinlik_km": o.derinlik_km, "M": o.M, "yer": o.yer}
            _, df = od.isc_okumalar(ev)
            if df.empty:
                satir["durum"] = "no_refs"
            else:
                df["evid"], df["zaman"], df["kaynak"] = o.evid, df.zaman.map(str), f"koeri_ek_{a.etiket}"
                satir["n_okuma"] = len(df)
                refler.append(df)
                for sta in sorted(set(df.istasyon) & set(ko.index)):
                    st = od.dalga_formu_indir(o.evid, sta, UTCDateTime(o.zaman))
                    satir["n_dalga"] += int(st is not None)
        except Exception as e:  # retried at the next run
            print("error", o.evid, str(e)[:100], flush=True)
            continue
        islendi += 1
        durum = pd.concat([durum, pd.DataFrame([satir])], ignore_index=True)
        durum.to_csv(durum_f, index=False)
        if refler:
            pd.concat(refler, ignore_index=True).to_csv(ref_f, index=False)
        print(satir, time.strftime("%H:%M:%S"), flush=True)
    print(f"done this run: {islendi}; total done {len(durum)}/{len(kat)}", flush=True)


if __name__ == "__main__":
    main()
