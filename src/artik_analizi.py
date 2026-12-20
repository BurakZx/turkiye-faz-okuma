"""WP2: residual analysis of the benchmark matches.

Residual = model pick time - reference time (matched picks only). Breaks it down by
reference phase subtype (Pg/Pn/Sg/Sn), by region, by distance bin, and per event (S).
Input: sonuclar/benchmark_{train,val,test}_eslesmeler.csv, olcek_referans.csv, olcek_bolme.csv.
Output: sonuclar/artik_{altfaz,bolge,mesafe,olay_S}.csv and artik_ozet.md.

Usage (project root): python src/artik_analizi.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
SONUC = KOK / "sonuclar"


def yukle() -> pd.DataFrame:
    es = pd.concat([pd.read_csv(SONUC / f"benchmark_{b}_eslesmeler.csv").assign(bolme=b)
                    for b in ("train", "val", "test")], ignore_index=True)
    ref = pd.read_csv(SONUC / "olcek_referans.csv")[["evid", "istasyon", "faz", "isf_faz"]]
    ref = ref.drop_duplicates(["evid", "istasyon", "faz"])
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")[["evid", "M", "bolge"]]
    return es.merge(ref, on=["evid", "istasyon", "faz"], how="left").merge(bol, on="evid", how="left")


def ozet(g: pd.DataFrame, anahtar: list[str]) -> pd.DataFrame:
    m = g[g.tp]
    a = m.groupby(anahtar).artik_s.agg(n="size", medyan="median", ortalama="mean",
                                       mutlak_ort=lambda x: x.abs().mean())
    toplam = g.groupby(anahtar).size().rename("referans")
    return a.join(toplam, how="right").assign(recall=lambda d: d.n / d.referans).round(3).reset_index()


def main() -> None:
    os.chdir(KOK)
    d = yukle()
    d["mesafe_bin"] = pd.cut(d.uzaklik_km, [0, 50, 100, 150, 200],
                             labels=["0-50", "50-100", "100-150", "150+"])
    ozet(d, ["model", "faz", "isf_faz"]).to_csv(SONUC / "artik_altfaz.csv", index=False)
    ozet(d, ["model", "faz", "bolge"]).to_csv(SONUC / "artik_bolge.csv", index=False)
    ozet(d, ["model", "faz", "mesafe_bin"]).to_csv(SONUC / "artik_mesafe.csv", index=False)
    s = d[d.faz == "S"]
    olay = ozet(s, ["evid"]).merge(
        s[["evid", "M", "bolge"]].drop_duplicates("evid"), on="evid").sort_values("n", ascending=False)
    olay.to_csv(SONUC / "artik_olay_S.csv", index=False)

    # all models pooled, S only: is one event driving the S bias?
    top = olay.head(10)
    md = ["# Residual analysis (model - reference, matched picks, all 6 models pooled per row)", "",
          "## By phase subtype", "",
          ozet(d, ["faz", "isf_faz"]).to_markdown(index=False), "",
          "## By distance bin", "", ozet(d, ["faz", "mesafe_bin"]).to_markdown(index=False), "",
          "## By region", "", ozet(d, ["faz", "bolge"]).to_markdown(index=False), "",
          "## S: ten events with the most matched picks", "", top.to_markdown(index=False), ""]
    (SONUC / "artik_ozet.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
