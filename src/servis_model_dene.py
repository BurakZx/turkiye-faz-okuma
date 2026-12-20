"""Smoke test: run the service readers (CRNN-v3, FT-w5) on one cached KOERI record and print the picks
next to the reference picks (sonuclar/olcek_referans.csv).

Usage: python src/servis_model_dene.py
"""
import sys
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime, read

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from servis.okuyucu import TorchOkuyucu  # noqa: E402


def main() -> None:
    bol = pd.read_csv(KOK / "sonuclar" / "olcek_bolme.csv")
    ref = pd.read_csv(KOK / "sonuclar" / "olcek_referans.csv")
    test_ev = set(bol[bol.bolme == "test"].evid)
    ref = ref[ref.evid.isin(test_ev)]
    okuyucular = {
        "crnn-v3": TorchOkuyucu.kontrol_noktasindan("crnn", KOK / "modeller" / "crnn_v3.pt", {"P": 0.45, "S": 0.35}),
        "ft-w5": TorchOkuyucu.kontrol_noktasindan("phasenet-stead", KOK / "modeller" / "pn_stead_ft_w5.pt",
                                                   {"P": 0.20, "S": 0.10}),
    }
    n = 0
    for (evid, sta), g in ref.groupby(["evid", "istasyon"]):
        f = KOK / "veri" / "mseed" / f"{evid}_{sta}.mseed"
        if not f.exists() or f.stat().st_size == 0:
            continue
        akis = read(str(f))
        print(f"== {evid} {sta}: reference", [(r.faz, str(UTCDateTime(r.zaman))[11:23]) for r in g.itertuples()])
        for ad, o in okuyucular.items():
            print("  ", ad, [(x.faz, str(x.zaman)[11:23], round(x.olasilik, 2)) for x in o.oku(akis)])
        n += 1
        if n >= 3:
            break


if __name__ == "__main__":
    main()
