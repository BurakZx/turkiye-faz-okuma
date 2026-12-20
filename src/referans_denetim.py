"""Reference-pick visual QA tool (WP1). UNTESTED draft written in a headless night run.

Draws a seeded random sample of KOERI/ISK reference picks, shows the cached
waveform around each pick and records accept (a) / reject (r) / unsure (u).
Offline: uses veri/mseed/{evid}_{station}.mseed already cached by on_deneme.py.

Usage (from ):
    .venv/bin/python src/referans_denetim.py --n 100 --seed 20261205
Keys: a = accept, r = reject, u = unsure, q = save and quit. Resumes from the output CSV.
Output: sonuclar/referans_denetim.csv (column gorsel_karar).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from obspy import UTCDateTime, read

KOK = Path(__file__).resolve().parent.parent
REF = KOK / "sonuclar" / "referans_okumalar.csv"
CIKTI = KOK / "sonuclar" / "referans_denetim.csv"
MSEED = KOK / "veri" / "mseed"
PENCERE = (-20.0, 40.0)  # seconds around the pick


def ornek_sec(n: int, seed: int) -> pd.DataFrame:
    ref = pd.read_csv(REF)
    ornek = ref.sample(n=min(n, len(ref)), random_state=seed)
    ornek = ornek.sort_values(["evid", "istasyon", "faz"]).reset_index(drop=True)
    ornek["gorsel_karar"] = ""
    return ornek


def ciz(satir: pd.Series) -> bool:
    dosya = MSEED / f"{satir.evid}_{satir.istasyon}.mseed"
    if not dosya.exists():
        return False
    t = UTCDateTime(satir.zaman)
    st = read(str(dosya))
    st.detrend("linear")
    st.filter("bandpass", freqmin=1.0, freqmax=10.0)
    st.trim(t + PENCERE[0], t + PENCERE[1])
    fig, eksenler = plt.subplots(len(st), 1, sharex=True, figsize=(11, 6))
    if len(st) == 1:
        eksenler = [eksenler]
    for ax, tr in zip(eksenler, st):
        ax.plot(tr.times() + PENCERE[0], tr.data, lw=0.6)
        ax.axvline(0, color="r")
        ax.set_ylabel(tr.stats.channel)
    eksenler[0].set_title(
        f"{satir.evid} {satir.istasyon} {satir.faz} ({satir.isf_faz}) {satir.uzaklik_km:.0f} km"
    )
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--png", action="store_true", help="headless: export one PNG per pick, no decisions")
    a = p.parse_args()

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        cikti_dir = KOK / "sonuclar" / "denetim_png"
        cikti_dir.mkdir(exist_ok=True)
        ornek = ornek_sec(a.n, a.seed)
        ornek.to_csv(KOK / "sonuclar" / "referans_denetim_ornek.csv", index=False)
        yok = 0
        for i, s in ornek.iterrows():
            try:
                ok = ciz(s)
            except Exception as e:  # short/odd traces
                print("skip", s.evid, s.istasyon, e)
                ok = False
            if ok:
                plt.savefig(cikti_dir / f"{i:03d}_{s.evid}_{s.istasyon}_{s.faz}.png", dpi=80)
            else:
                yok += 1
            plt.close("all")
        print(f"png: {len(ornek) - yok}, skipped: {yok}")
        return

    df = pd.read_csv(CIKTI, keep_default_na=False) if CIKTI.exists() else ornek_sec(a.n, a.seed)
    durdur = {"q": False}

    for i in range(len(df)):
        if df.loc[i, "gorsel_karar"] or durdur["q"]:
            continue
        if not ciz(df.loc[i]):
            df.loc[i, "gorsel_karar"] = "no_waveform"
            continue

        def tus(e, i=i):
            if e.key in ("a", "r", "u"):
                df.loc[i, "gorsel_karar"] = {"a": "accept", "r": "reject", "u": "unsure"}[e.key]
                plt.close("all")
            elif e.key == "q":
                durdur["q"] = True
                plt.close("all")

        plt.gcf().canvas.mpl_connect("key_press_event", tus)
        plt.show()
        df.to_csv(CIKTI, index=False)
    df.to_csv(CIKTI, index=False)
    print(df["gorsel_karar"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
