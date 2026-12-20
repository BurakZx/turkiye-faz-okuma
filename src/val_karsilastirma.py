"""Compare models on VALIDATION rows only (never reads test rows): best-threshold F1 per phase and per val set.

Used for data/recipe decisions so that no test set is touched. Both models get the same optimism (thresholds and
checkpoints come from validation data), so differences are indicative, not a generalisation claim.

Usage: python src/val_karsilastirma.py pn_M0f pn_M3f
Output: sonuclar/val_karsilastirma_<names>.csv
"""
import sys
from pathlib import Path

import pandas as pd

SONUC = Path(__file__).resolve().parents[1] / "sonuclar"
satir = []
for ad in sys.argv[1:]:
    d = pd.read_csv(SONUC / f"{ad}_metrikler.csv")
    d = d[d.bolme.str.startswith("val")]  # validation rows only
    for (b, fz), g in d.groupby(["bolme", "faz"]):
        i = g.F1.idxmax()
        satir.append({"model": ad, "val_set": b, "faz": fz, "referans": int(g.loc[i, "referans"]),
                      "best_thr": g.loc[i, "esik"], "F1": round(g.loc[i, "F1"], 3)})
t = pd.DataFrame(satir)
t.to_csv(SONUC / f"val_karsilastirma_{'_'.join(sys.argv[1:])}.csv", index=False)
print(t.pivot_table(index=["val_set", "faz", "referans"], columns="model", values="F1").to_string())
