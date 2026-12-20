"""Download pre-event noise (KOERI FDSN) for stations that already have an event record.

For each selected (event, station) it fetches 300 s ending 10 s before the origin-time record starts
(record = origin - 5 s ... origin + 90 s), so the window is pure background noise unless another earthquake
is in it (not screened). Resumable: files veri/gurultu/{evid}_{sta}.mseed; empty file = not available.
Only the train split is used (noise windows are a training aid); seeded sample, capped by --max.

Usage (project root): python src/veri_gurultu.py --max 600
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

KOK, VERI, SONUC = od.KOK, od.VERI, od.SONUC
os.chdir(KOK)
HEDEF = VERI / "gurultu"
UZUNLUK = 300.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    HEDEF.mkdir(exist_ok=True)
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    train = set(bol[bol.bolme == "train"].evid)
    adaylar = sorted(f for f in (VERI / "mseed").glob("*.mseed")
                     if f.stat().st_size > 0 and f.name.split("_")[0] in train)
    rng = pd.Series(adaylar).sample(n=min(a.max, len(adaylar)), random_state=a.seed)
    var = yok = 0
    for f in rng:
        hedef = HEDEF / f.name
        if hedef.exists():
            var += hedef.stat().st_size > 0
            continue
        try:
            st = read(str(f))
            tr = st[0]
            bit = tr.stats.starttime - 10.0
            bas = bit - UZUNLUK
            url = (f"{od.KOERI}/dataselect/1/query?network={tr.stats.network}&station={tr.stats.station}"
                   f"&channel={tr.stats.channel[:2]}?&starttime={bas.isoformat()}&endtime={bit.isoformat()}")
            veri = od.http_get(url, timeout=60)
            gurultu = read(io.BytesIO(veri)) if veri else Stream()
            gurultu.merge(method=1, fill_value=0)
            konum = tr.stats.location
            gurultu = Stream([t for t in gurultu if t.stats.location == konum])
            if len({t.stats.channel[-1] for t in gurultu}) >= 3:
                gurultu.write(str(hedef), format="MSEED")
                var += 1
            else:
                hedef.write_bytes(b"")
                yok += 1
        except Exception:
            hedef.write_bytes(b"")
            yok += 1
    print(f"noise records available: {var}, not available: {yok}, candidates: {len(adaylar)}")


if __name__ == "__main__":
    main()
