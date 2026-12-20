"""Quick metadata check (read-only): which stations carry the AFAD-only reference picks (no KOERI waveform).

Usage: python src/afad_istasyonlar.py
"""
import pandas as pd
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
ref = pd.read_csv(KOK / "sonuclar" / "olcek_referans.csv")
ko = pd.read_csv(KOK / "veri" / "ko_istasyonlar.txt", sep="|")
ko.columns = [c.strip("# ").strip() for c in ko.columns]
kok = set(ko["Station"])
yok = ref[~ref.istasyon.isin(kok)]
print("picks:", len(ref), "without a KO station:", len(yok), f"({len(yok) / len(ref):.0%})")
print("agency of those picks:", yok.ajans.value_counts().to_dict())
st = yok.groupby("istasyon").size().sort_values(ascending=False)
print("distinct stations:", len(st), "top 15:", st.head(15).to_dict())
print("numeric-looking codes:", int(st.index.str.fullmatch(r"\d+").sum()), "of", len(st))
print("share of picks covered by top 50 stations:", round(st.head(50).sum() / len(yok), 2))
