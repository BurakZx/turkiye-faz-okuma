"""WP1: coverage summary by region + event/time-based split of the scaled dataset.

Reads veri/olay_katalogu.csv, sonuclar/olcek_durum.csv, sonuclar/olcek_referans.csv and
veri/mseed. Writes sonuclar/olcek_kapsam.csv, sonuclar/olcek_kapsam_ozet.md and
sonuclar/olcek_bolme.csv (event -> train/val/test; split by event in time order, so no event and
no later time leaks across splits).

Usage (project root): python src/kapsam_ve_bolme.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
VERI, SONUC = KOK / "veri", KOK / "sonuclar"
ORAN = (0.70, 0.15, 0.15)  # train / val / test, by event count in time order


def bolge(enlem: float, boylam: float) -> str:
    """Coarse region label (bounding boxes; first match wins)."""
    if 36.0 <= enlem <= 40.5 and 36.0 <= boylam <= 42.5:
        return "East Anatolia (EAF/Kahramanmaras)"
    if 39.8 <= enlem <= 41.6 and 26.0 <= boylam <= 31.5:
        return "Marmara"
    if 35.5 <= enlem <= 40.0 and 25.5 <= boylam < 30.0:
        return "Aegean/West Anatolia"
    if 40.0 <= enlem <= 42.5 and 31.5 < boylam <= 41.0:
        return "North Anatolia/Black Sea"
    return "Other (Central/South/outside)"


def olay_bolme(kat: pd.DataFrame, oran=ORAN) -> pd.Series:
    """Time-ordered event split: earliest events train, latest test."""
    s = kat.sort_values("zaman").reset_index(drop=True)
    n = len(s)
    a, b = int(round(n * oran[0])), int(round(n * (oran[0] + oran[1])))
    etiket = ["train"] * a + ["val"] * (b - a) + ["test"] * (n - b)
    return pd.Series(etiket, index=s.evid, name="bolme")


def dalga_var(evid: str, sta: str) -> bool:
    f = VERI / "mseed" / f"{evid}_{sta}.mseed"
    return f.exists() and f.stat().st_size > 0


def main() -> None:
    os.chdir(KOK)
    kat = pd.read_csv(VERI / "olay_katalogu.csv")
    durum = pd.read_csv(SONUC / "olcek_durum.csv")
    ref = pd.read_csv(SONUC / "olcek_referans.csv")
    kat["bolge"] = [bolge(a, b) for a, b in zip(kat.enlem, kat.boylam)]
    kat["bolme"] = kat.evid.map(olay_bolme(kat))
    kat[["evid", "zaman", "enlem", "boylam", "M", "bolge", "bolme"]].to_csv(
        SONUC / "olcek_bolme.csv", index=False)

    ref = ref.merge(kat[["evid", "bolge", "bolme"]], on="evid", how="left")
    ref["dalga"] = [dalga_var(e, s) for e, s in zip(ref.evid, ref.istasyon)]
    islendi = kat[kat.evid.isin(durum.evid)]
    satirlar = []
    for ad, g in [("ALL", ref)] + list(ref.groupby("bolge")):
        ev = islendi if ad == "ALL" else islendi[islendi.bolge == ad]
        satirlar.append({
            "bolge": ad, "olay": len(ev), "okuma": len(g),
            "P": int((g.faz == "P").sum()), "S": int((g.faz == "S").sum()),
            "ISK": int((g.ajans == "ISK").sum()), "AFAD": int((g.ajans == "AFAD").sum()),
            "dalgali_okuma": int(g.dalga.sum()),
            "dalgali_P": int(((g.faz == "P") & g.dalga).sum()),
            "dalgali_S": int(((g.faz == "S") & g.dalga).sum()),
        })
    ozet = pd.DataFrame(satirlar)
    ozet.to_csv(SONUC / "olcek_kapsam.csv", index=False)

    bol = ref.groupby("bolme").agg(okuma=("faz", "size"), dalgali=("dalga", "sum"))
    bol["olay"] = islendi.groupby("bolme").size()
    md = ["# Coverage summary (WP1)", "",
          f"Catalog events: {len(kat)}; processed: {len(durum)} "
          f"(ok {int((durum.durum == 'ok').sum())}, no_refs {int((durum.durum == 'no_refs').sum())}).",
          "", "## By region", "", ozet.to_markdown(index=False), "",
          "## By split (event, time ordered 70/15/15)", "", bol.to_markdown(), ""]
    (SONUC / "olcek_kapsam_ozet.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
