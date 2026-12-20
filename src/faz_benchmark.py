"""WP2: benchmark the six pretrained SeisBench models on the scaled KOERI/ISK/AFAD reference set.

Uses cached waveforms (veri/mseed) and reference picks (sonuclar/olcek_referans.csv) for the events
in a split (sonuclar/olcek_bolme.csv). Matching/metrics reuse on_deneme.eslestir (P +-0.5 s, S +-1.0 s;
FP counted only at stations/phases that have a reference, as in the pilot).
Only picks WITH a cached waveform are evaluated (KOERI waveforms only).

Usage (project root):
    python src/faz_benchmark.py --bolme test
Output: sonuclar/benchmark_<bolme>_metrikler.csv, _eslesmeler.csv
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402

KOK, VERI, SONUC = od.KOK, od.VERI, od.SONUC
os.chdir(KOK)


def olay_akis(evid: str, kat_satir, ref: pd.DataFrame, ko: pd.DataFrame):
    """Stream of cached waveforms for stations with refs; refs restricted to those stations."""
    st, tutulan = Stream(), []
    for sta in sorted(ref.istasyon.unique()):
        f = VERI / "mseed" / f"{evid}_{sta}.mseed"
        if sta not in ko.index or not f.exists() or f.stat().st_size == 0:
            continue
        km_ko = gps2dist_azimuth(kat_satir.enlem, kat_satir.boylam,
                                 ko.loc[sta, "Latitude"], ko.loc[sta, "Longitude"])[0] / 1000
        if abs(km_ko - ref[ref.istasyon == sta].uzaklik_km.iloc[0]) > 5:
            continue  # same code, different station
        try:
            st += read(str(f))
            tutulan.append(sta)
        except Exception:
            continue
    return st, ref[ref.istasyon.isin(tutulan)]


def main() -> None:
    import seisbench.models as sbm
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme", default="test", choices=["train", "val", "test"])
    ap.add_argument("--max-olay", type=int, default=0, help="0 = all events in split")
    a = ap.parse_args()

    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    bol = bol[bol.bolme == a.bolme]
    ref_tum = pd.read_csv(SONUC / "olcek_referans.csv")
    ko = od.ko_istasyonlari()
    akislar, refler = {}, []
    for o in bol.itertuples():
        r = ref_tum[ref_tum.evid == o.evid]
        if r.empty:
            continue
        r = r.assign(zaman=r.zaman.map(UTCDateTime))
        st, r = olay_akis(o.evid, o, r, ko)
        if len(st) and len(r):
            akislar[o.evid] = st
            refler.append(r)
        if a.max_olay and len(akislar) >= a.max_olay:
            break
    ref_hep = pd.concat(refler, ignore_index=True)
    print(f"split={a.bolme}: {len(akislar)} events, {len(ref_hep)} picks with waveform "
          f"({(ref_hep.faz == 'P').sum()} P, {(ref_hep.faz == 'S').sum()} S)", flush=True)

    ozet, eslesme_tum = [], []
    for mimari, agirlik in od.MODELLER:
        ad = f"{mimari}-{agirlik}"
        model = getattr(sbm, mimari).from_pretrained(agirlik)
        model.eval()
        kayit, fp_top, sure = [], {"P": 0, "S": 0}, 0.0
        for evid, st in akislar.items():
            t = time.perf_counter()
            try:
                cikti = model.classify(st.copy(), P_threshold=od.ESIK, S_threshold=od.ESIK)
            except Exception as e:
                print("classify error", ad, evid, e, flush=True)
                continue
            sure += time.perf_counter() - t
            pk = pd.DataFrame([{"istasyon": p.trace_id.split(".")[1], "faz": p.phase,
                                "zaman": p.peak_time} for p in cikti.picks])
            if pk.empty:
                pk = pd.DataFrame(columns=["istasyon", "faz", "zaman"])
            k, fp = od.eslestir(ref_hep[ref_hep.evid == evid], pk)
            for x in k:
                x.update(model=ad, evid=evid)
            kayit += k
            for f in fp_top:
                fp_top[f] += fp[f]
        df = pd.DataFrame(kayit)
        eslesme_tum.append(df)
        for faz in ("P", "S"):
            d = df[df.faz == faz]
            tp = int(d.tp.sum())
            h = d[d.tp].artik_s.astype(float)
            fp = fp_top[faz]
            prec = tp / (tp + fp) if tp + fp else np.nan
            rec = tp / len(d) if len(d) else np.nan
            ozet.append({"bolme": a.bolme, "model": ad, "faz": faz, "referans": len(d), "TP": tp,
                         "FP": fp, "FN": len(d) - tp, "precision": prec, "recall": rec,
                         "F1": 2 * prec * rec / (prec + rec) if prec and rec else 0.0,
                         "MAE_s": h.abs().mean(),
                         "RMSE_s": math.sqrt((h ** 2).mean()) if len(h) else np.nan,
                         "ortalama_artik_s": h.mean(), "sure_s": sure})
        print(f"  {ad}: FP={fp_top}, {sure:.0f} s", flush=True)

    pd.DataFrame(ozet).to_csv(SONUC / f"benchmark_{a.bolme}_metrikler.csv", index=False)
    pd.concat(eslesme_tum).to_csv(SONUC / f"benchmark_{a.bolme}_eslesmeler.csv", index=False)
    print(pd.DataFrame(ozet).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
