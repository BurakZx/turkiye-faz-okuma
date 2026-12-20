"""Round 2: validation analysis of candidates. Thresholds per phase are chosen on V1; the F1 on V2 uses the V1 thresholds
(V2 was NOT used for any choice of the candidate list... except where stated); paired event-level bootstrap on V2 and V1.
Usage: .venv/bin/python src/tur2_analiz.py NAME [NAME ...]   (counts must exist in sonuclar/tur2/)
Output: sonuclar/tur2/dogrulama_ozet.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tur2_ortak as o

REF = ["PN-stead", "EQT-instance"]


def yukle(ad):
    return pd.read_csv(o.SON / f"cnt_val_{ad}.csv")


def ozet(adlar, temel=("PN-stead", "EQT-instance", "CRNN-s42")):
    sat, boot = [], {}
    rng = np.random.default_rng(7)
    for yar in ("V1", "V2"):
        d0 = yukle("PN-stead")
        evs_all = sorted(d0.evid.unique())
        evs = [e for e in evs_all if o.yarim(e) == yar]
        idx = rng.integers(0, len(evs), size=(2000, len(evs)))
        evs1 = [e for e in evs_all if o.yarim(e) == "V1"]
        for ad in adlar:
            d = yukle(ad)
            for fz in ("P", "S"):
                esik, f_v1 = o.en_iyi_esik(d, evs1, fz)
                boot[(yar, ad, fz)] = o.boot_f1(d, evs, fz, esik, idx)
                sat.append({"yarim": yar, "aday": ad, "faz": fz, "esik_V1": esik, "F1": round(o.f1_at(d, evs, fz, esik), 3),
                            "olay": len(evs)})
    out = pd.DataFrame(sat)
    fark = []
    for yar in ("V1", "V2"):
        for ad in adlar:
            for fz in ("P", "S"):
                for b in temel:
                    if (yar, b, fz) not in boot or b == ad:
                        continue
                    df = boot[(yar, ad, fz)] - boot[(yar, b, fz)]
                    fark.append({"yarim": yar, "aday": ad, "faz": fz, "karsi": b, "dF1": round(df.mean(), 3),
                                 "ci_lo": round(np.quantile(df, .025), 3), "ci_hi": round(np.quantile(df, .975), 3)})
    return out, pd.DataFrame(fark)


if __name__ == "__main__":
    adlar = sys.argv[1:]
    out, fark = ozet(sorted(set(adlar) | {"PN-stead", "EQT-instance", "CRNN-s42"}))
    import os
    cikti = o.SON.parent / os.environ.get("TUR_CIKTI", "tur2")  # round 3 writes to sonuclar/tur3 so round-2 tables stay untouched
    cikti.mkdir(exist_ok=True)
    out.to_csv(cikti / "dogrulama_ozet.csv", index=False)
    fark.to_csv(cikti / "dogrulama_farklar.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index="aday", columns=["yarim", "faz"], values="F1").to_string())
    print(fark[fark.yarim == "V1"].to_string(index=False))
