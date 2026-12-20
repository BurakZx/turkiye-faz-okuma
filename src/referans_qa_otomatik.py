"""WP1 QA: automatic screening of reference picks with an STA/LTA onset check (no human labels needed).

For every reference pick that has a cached KOERI waveform: band-pass 1-10 Hz, classic STA/LTA
(STA 0.5 s, LTA 5 s) on Z (P) or on the vector sum of the horizontals (S), look for the strongest
ratio within +-1.0 s of the reference pick (P) or +-1.5 s (S). A pick is `onset_ok` if that maximum
reaches 3.0 (P) / 2.0 (S) (S is weaker because the LTA window contains the P coda), and the
location of the maximum relative to the pick is stored. This is a heuristic screen, not ground truth:
a failed check means "no clear onset at the reference time", not "wrong pick".

Usage (project root): python src/referans_qa_otomatik.py
Output: sonuclar/referans_qa_otomatik.csv (per pick), referans_qa_ozet.csv (rates by agency/phase/distance)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.signal.trigger import classic_sta_lta

KOK = Path(__file__).resolve().parents[1]
SONUC, VERI = KOK / "sonuclar", KOK / "veri"
STA, LTA = 0.5, 5.0
PENCERE = {"P": 1.0, "S": 1.5}
ESIK = {"P": 3.0, "S": 2.0}


def kontrol(akis, faz: str, t: UTCDateTime):
    st = akis.copy()
    st.detrend("linear")
    st.filter("bandpass", freqmin=1.0, freqmax=10.0)
    bil = {tr.stats.channel[-1]: tr for tr in st}
    if faz == "P":
        tr = bil.get("Z")
        if tr is None:
            return None
        veri, sr, t0 = tr.data.astype(float), tr.stats.sampling_rate, tr.stats.starttime
    else:
        h = [bil.get(k) for k in ("N", "E")] if "N" in bil else [bil.get(k) for k in ("1", "2")]
        if any(x is None for x in h):
            return None
        L = min(len(h[0].data), len(h[1].data))
        veri = np.sqrt(h[0].data[:L].astype(float) ** 2 + h[1].data[:L].astype(float) ** 2)
        sr, t0 = h[0].stats.sampling_rate, h[0].stats.starttime
    if len(veri) < int((STA + LTA) * sr) + 10:
        return None
    r = classic_sta_lta(veri, int(STA * sr), int(LTA * sr))
    i0 = int(round((t - t0) * sr))
    w = int(PENCERE[faz] * sr)
    lo, hi = max(i0 - w, int(LTA * sr)), min(i0 + w, len(r))
    if hi <= lo:
        return None
    seg = r[lo:hi]
    k = int(np.argmax(seg))
    return float(seg[k]), (lo + k - i0) / sr


def main() -> None:
    import sys
    os.chdir(KOK)
    # optional: python referans_qa_otomatik.py <label> checks an additional set (ek_<label>_*, veri/koeri_ek_<label>)
    et = sys.argv[1] if len(sys.argv) > 1 else None
    if et:
        ref = pd.concat([pd.read_csv(f) for f in SONUC.glob(f"ek_{et}*_referans.csv")], ignore_index=True)
        ref = ref.drop_duplicates(["evid", "istasyon", "faz"])
        mdir, cikti, ozet_f = VERI / f"koeri_ek_{et}" / "mseed", f"referans_qa_ek_{et}.csv", f"referans_qa_ek_{et}_ozet.csv"
    else:
        ref = pd.read_csv(SONUC / "olcek_referans.csv")
        mdir, cikti, ozet_f = VERI / "mseed", "referans_qa_otomatik.csv", "referans_qa_ozet.csv"
    satir = []
    cache = {}
    for r in ref.itertuples():
        f = mdir / f"{r.evid}_{r.istasyon}.mseed"
        if not f.exists() or f.stat().st_size == 0:
            continue
        if f not in cache:
            cache.clear()  # keep memory low: refs are grouped by event/station
            try:
                cache[f] = read(str(f))
            except Exception:
                cache[f] = None
        akis = cache[f]
        if akis is None:
            continue
        res = kontrol(akis, r.faz, UTCDateTime(r.zaman))
        if res is None:
            continue
        satir.append({"evid": r.evid, "istasyon": r.istasyon, "faz": r.faz, "isf_faz": r.isf_faz,
                      "ajans": r.ajans, "uzaklik_km": r.uzaklik_km, "sta_lta_maks": round(res[0], 2),
                      "maks_konum_s": round(res[1], 2), "onset_ok": res[0] >= ESIK[r.faz]})
    d = pd.DataFrame(satir)
    d.to_csv(SONUC / cikti, index=False)
    d["mesafe"] = pd.cut(d.uzaklik_km, [0, 50, 100, 150, 200], labels=["0-50", "50-100", "100-150", "150+"])
    ozet = []
    for anahtar in (["faz"], ["faz", "ajans"], ["faz", "isf_faz"], ["faz", "mesafe"]):
        o = d.groupby(anahtar, observed=True).agg(n=("onset_ok", "size"), onset_ok=("onset_ok", "mean"),
                                                  medyan_maks=("sta_lta_maks", "median"),
                                                  medyan_konum_s=("maks_konum_s", "median")).round(3)
        ozet.append(o.reset_index().assign(grup="+".join(anahtar)))
    pd.concat(ozet).to_csv(SONUC / ozet_f, index=False)
    for o in ozet:
        print(o.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
