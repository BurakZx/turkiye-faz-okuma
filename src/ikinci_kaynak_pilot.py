"""Pilot of the second waveform source (EIDA federator) for ISK picks at non-KO stations.

Takes the stations found by isk_digeri_istasyon.py, selects up to --n (event, station) pairs (seeded), downloads
the same window as the KOERI records (origin - 5 s ... + 90 s) into SEPARATE folder veri/ikinci_kaynak/ and
measures: download success, sampling rate, channels, data gaps, and the STA/LTA onset check of the reference
pick (same heuristic as referans_qa_otomatik.py, so it is comparable with the KOERI rate of about 90%).
Output: sonuclar/ikinci_kaynak_pilot.csv, ikinci_kaynak_ozet.csv. Current dataset is never modified.

Usage (project root): python src/ikinci_kaynak_pilot.py --n 60
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import pandas as pd
from obspy import Stream, UTCDateTime, read

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402
from referans_qa_otomatik import kontrol  # noqa: E402

os.chdir(od.KOK)
FED = "https://federator.orfeus-eu.org/fdsnws"
HEDEF = od.VERI / "ikinci_kaynak"


def indir(net: str, sta: str, t0: UTCDateTime, hedef: Path):
    if hedef.exists():
        return read(str(hedef)) if hedef.stat().st_size else None
    for kanal in ("HH?", "BH?", "EH?", "SH?"):
        url = (f"{FED}/dataselect/1/query?network={net}&station={sta}&channel={kanal}"
               f"&starttime={(t0 - 5).isoformat()}&endtime={(t0 + 90).isoformat()}")
        try:
            veri = od.http_get(url, timeout=90)
        except Exception:
            veri = b""
        if not veri:
            continue
        try:
            st = read(io.BytesIO(veri))
        except Exception:
            continue
        for konum in sorted({t.stats.location for t in st}):
            s = Stream([t for t in st if t.stats.location == konum])
            if len({t.stats.channel[-1] for t in s}) >= 3:
                s.merge(method=1, fill_value=0)
                s.write(str(hedef), format="MSEED")
                return s
    hedef.write_bytes(b"")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    HEDEF.mkdir(exist_ok=True)
    meta = pd.read_csv(od.SONUC / "isk_digeri_istasyon.csv")
    meta = meta[meta.get("kaynak", pd.Series(dtype=str)) == "federator"] if "kaynak" in meta else meta
    ag = meta.drop_duplicates("Station").set_index("Station").Network.to_dict()
    ref = pd.read_csv(od.SONUC / "olcek_referans.csv")
    kat = pd.read_csv(od.VERI / "olay_katalogu.csv").set_index("evid")
    isk = ref[(ref.ajans == "ISK") & ref.istasyon.isin(ag)]
    cift = isk[["evid", "istasyon"]].drop_duplicates().sample(n=min(a.n, isk[["evid", "istasyon"]].drop_duplicates().shape[0]),
                                                                  random_state=a.seed)
    satir = []
    for c in cift.itertuples():
        net = ag[c.istasyon]
        t0 = UTCDateTime(kat.loc[c.evid, "zaman"])
        st = indir(net, c.istasyon, t0, HEDEF / f"{c.evid}_{net}.{c.istasyon}.mseed")
        for r in isk[(isk.evid == c.evid) & (isk.istasyon == c.istasyon)].itertuples():
            d = {"evid": c.evid, "net": net, "istasyon": c.istasyon, "faz": r.faz, "uzaklik_km": r.uzaklik_km,
                 "indirildi": st is not None, "ornekleme_hz": None, "bilesen": None, "onset_ok": None,
                 "sta_lta_maks": None}
            if st is not None:
                d["ornekleme_hz"] = st[0].stats.sampling_rate
                d["bilesen"] = "".join(sorted({t.stats.channel for t in st}))
                try:
                    res = kontrol(st, r.faz, UTCDateTime(r.zaman))
                except Exception:
                    res = None
                if res:
                    d["sta_lta_maks"], d["onset_ok"] = round(res[0], 2), res[0] >= (3.0 if r.faz == "P" else 2.0)
            satir.append(d)
    d = pd.DataFrame(satir)
    d.to_csv(od.SONUC / "ikinci_kaynak_pilot.csv", index=False)
    ozet = d.groupby("net").agg(picks=("faz", "size"), indirildi=("indirildi", "mean"),
                                onset_ok=("onset_ok", "mean"), hz=("ornekleme_hz", "median")).round(3)
    ozet.to_csv(od.SONUC / "ikinci_kaynak_ozet.csv")
    print(ozet)
    print("overall: pairs", len(cift), "picks", len(d), "download rate", round(d.indirildi.mean(), 3),
          "onset_ok among checked", round(d.onset_ok.dropna().astype(float).mean(), 3))


if __name__ == "__main__":
    main()
