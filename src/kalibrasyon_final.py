"""Calibration of the FINAL frozen models (CRNN-M3f, FT-M3f, 3 seeds each) on VALIDATION data only
(old val + y2010 val + m40 val). The 2026 test set is not touched. Same convention as kalibrasyon.py:
a pick is correct if the same station has a reference of that phase within tolerance; picks without a
reference are not labelled. Per model and phase: ECE (10 bins) at the frozen operating threshold, and the lowest
validation threshold whose accepted picks reach 0.90 precision (n >= 20), if any.
Output: sonuclar/kalibrasyon_final.csv (per seed) and kalibrasyon_final_grup.csv (group means).
Usage: gpu-lock python src/kalibrasyon_final.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_2026 as fi  # noqa: E402
import egitim_crnn as eg  # noqa: E402
import kalibrasyon as ka  # noqa: E402
import on_deneme as od  # noqa: E402

HEDEF = 0.90


def main():
    esik = json.loads(fi.ESIK_JSON.read_text())
    val = eg.izleri_yukle("val") + eg.izleri_ek("y2010", "val") + eg.izleri_ek("m40", "val")
    satir = []
    for ad, (grp, kind, ref) in fi.model_listesi().items():
        if kind == "sb":
            continue
        m = fi.yukle(kind, ref)
        e = esik[ad]
        parca = []
        for ev in sorted({d["evid"] for d in val}):
            g = [d for d in val if d["evid"] == ev]
            pk = pd.concat([fi.tahmin(kind, m, d, min(e.values())) for d in g], ignore_index=True)
            rf = pd.concat([d["ref"] for d in g], ignore_index=True)
            pk = pk[pd.Series([(r.p >= e[r.faz]) for r in pk.itertuples()], index=pk.index, dtype=bool)]
            parca.append(ka.etiketle(pk, rf))
        et = pd.concat(parca, ignore_index=True)
        for faz in ("P", "S"):
            v = et[et.faz == faz]
            sec = None
            for thr in np.arange(e[faz], 1.0, 0.01):
                a = v[v.p >= thr]
                if len(a) >= 20 and a.dogru.mean() >= HEDEF:
                    sec = round(float(thr), 2)
                    break
            satir.append({"model": ad, "grup": grp, "faz": faz, "esik": e[faz], "val_picks": len(v),
                          "val_precision": round(v.dogru.mean(), 3), "ECE_val": round(ka.ece(v)[0], 3),
                          "kabul_esigi_090": sec})
        print("done", ad, flush=True)
    d = pd.DataFrame(satir)
    d.to_csv(od.SONUC / "kalibrasyon_final.csv", index=False)
    g = d.groupby(["grup", "faz"]).agg(ECE_min=("ECE_val", "min"), ECE_max=("ECE_val", "max"), ECE_ort=("ECE_val", "mean"),
                                       prec_ort=("val_precision", "mean"), picks_ort=("val_picks", "mean"),
                                       kabul_var=("kabul_esigi_090", lambda x: int(x.notna().sum()))).reset_index()
    g.to_csv(od.SONUC / "kalibrasyon_final_grup.csv", index=False)
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
