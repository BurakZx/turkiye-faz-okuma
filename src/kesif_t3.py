"""EXPLORATORY, POST HOC (planned AFTER the t3c results were seen): paired event bootstrap on t3c for
CRNN-D - CRNN-M3f, CRNN-D - FT-M3f, CRNN-D - Topluluk-E, CRNN-S3 - CRNN-M3f (P and S), Holm over these 8 per phase family jointly.
Same frozen checkpoints, thresholds, items, grid and bootstrap indices as final_t3.py. Per-event counts are recomputed here (they
were not saved). Checks that every F1 equals sonuclar/t3_f1.csv. Writes ONLY sonuclar/tur3/kesif_*.csv; never touches t3_f1.csv,
t3_farklar.csv or the lock file. Usage: gpu-lock .venv-gpu/bin/python -u src/kesif_t3.py"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg
import final_2026 as fi
import final_t3 as ft
import tur2_ortak as o

GRUP = ["CRNN-M3f", "FT-M3f", "R2:CRNN-S3", "R3:CRNN-D", "R3:Topluluk-E"]
spec = [s for s in json.loads(ft.SPEC.read_text()) if s["group"] in GRUP]
izler = eg.izleri_ek("t3c", "test")
evs = sorted({d["evid"] for d in izler})
idx = np.random.default_rng(42).integers(0, len(evs), size=(2000, len(evs)))  # identical to final_t3.py
ref = pd.read_csv(fi.SONUC / "t3_f1.csv").set_index(["model", "faz"])
boot, ok = {}, True
for s in spec:
    kind, m = ft.model_yukle(s)
    with torch.no_grad():
        d = fi.sayim(kind, m, izler)
    for fz in ("P", "S"):
        es = min(fi.GRID, key=lambda t: abs(t - s["esik"][fz]))
        g = d[(d.faz == fz) & (d.esik == es)].set_index("evid").reindex(evs).fillna(0)
        T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
        boot[(s["name"], fz)] = 2 * T / np.maximum(2 * T + FP + FN, 1)
        f1 = round(o.f1sayi(g), 3)
        if abs(f1 - ref.loc[(s["name"], fz), "F1"]) > 1e-9:
            ok = False
            print("MISMATCH", s["name"], fz, f1, ref.loc[(s["name"], fz), "F1"], flush=True)
    print("done", s["name"], flush=True)
print("all F1 equal t3_f1.csv:", ok, flush=True)
gb = {}
for grp in GRUP:
    for fz in ("P", "S"):
        adlar = [s["name"] for s in spec if s["group"] == grp]
        gb[(grp, fz)] = np.mean([boot[(a, fz)] for a in adlar], axis=0)
        gref = ref.loc[(f"{grp} (mean over {len(adlar)})", fz)]
        lo, hi = round(np.quantile(gb[(grp, fz)], .025), 3), round(np.quantile(gb[(grp, fz)], .975), 3)
        if (lo, hi) != (gref.ci_lo, gref.ci_hi):
            ok = False
            print("CI MISMATCH", grp, fz, lo, hi, gref.ci_lo, gref.ci_hi, flush=True)
print("group CIs equal t3_f1.csv:", ok, flush=True)
PAIRS = [("R3:CRNN-D", "CRNN-M3f"), ("R3:CRNN-D", "FT-M3f"), ("R3:CRNN-D", "R3:Topluluk-E"), ("R2:CRNN-S3", "CRNN-M3f")]
sat = []
for fz in ("S", "P"):
    for a, b in PAIRS:
        df = gb[(a, fz)] - gb[(b, fz)]
        p = max(2 * min(float((df <= 0).mean()), float((df >= 0).mean())), 1 / len(df))
        sat.append({"faz": fz, "A": a, "B": b, "dF1": round(df.mean(), 3), "ci_lo": round(np.quantile(df, .025), 3),
                    "ci_hi": round(np.quantile(df, .975), 3), "p": round(p, 4), "_d": df, "_p": p})
m_ = len(sat)
onceki = 0.0
for r_, i_ in enumerate(sorted(range(m_), key=lambda i: sat[i]["_p"])):
    onceki = max(onceki, min(1.0, (m_ - r_) * sat[i_]["_p"]))
    sat[i_]["p_holm"] = round(onceki, 4)
for x in sat:
    d_ = x.pop("_d"); x.pop("_p")
    x["ci_lo_duz"] = round(np.quantile(d_, .025 / m_), 3); x["ci_hi_duz"] = round(np.quantile(d_, 1 - .025 / m_), 3)
out = fi.SONUC / "tur3"
pd.DataFrame(sat).to_csv(out / "kesif_farklar.csv", index=False)
pd.DataFrame([{"kontrol": "F1 ve araliklar t3_f1.csv ile ayni", "sonuc": ok}]).to_csv(out / "kesif_kontrol.csv", index=False)
print(pd.DataFrame(sat).to_string(index=False))
