"""Round 2: validation harness. Counts per (event, threshold, phase) are cached per candidate in sonuclar/tur2/.
Validation items = old val + y2010 val + m40 val (same as round 1). V1/V2 = split of validation EVENTS by md5(evid) parity."""
from __future__ import annotations
import hashlib, os, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import final_2026 as fi  # noqa: E402
import on_deneme as od  # noqa: E402

SON = od.SONUC / "tur2"
SON.mkdir(exist_ok=True)
GRID = fi.GRID


def val_izler():
    return eg.izleri_yukle("val") + eg.izleri_ek("y2010", "val") + eg.izleri_ek("m40", "val")


def yarim(evid: str) -> str:
    return "V1" if int(hashlib.md5(evid.encode()).hexdigest(), 16) % 2 == 0 else "V2"


def sayimla(ad: str, model, izler, onek="val", kod=None):
    f = SON / f"cnt_{onek}_{ad}{'__kod' + str(kod['gamma']) + '_' + str(kod['gamma_son']) if kod else ''}.csv"
    if f.exists():
        return pd.read_csv(f)
    model = model.to(fi.CIHAZ).eval()
    eg.KOD = kod
    with torch.no_grad():
        d = fi.sayim("x", model, izler)
    eg.KOD = None
    d.to_csv(f, index=False)
    return d


def f1sayi(g):
    return 2 * g.TP.sum() / max(2 * g.TP.sum() + g.FP.sum() + g.FN.sum(), 1)


def en_iyi_esik(d, evs, faz):
    """Threshold (from GRID) maximising pooled F1 on the events `evs`."""
    g = d[(d.faz == faz) & d.evid.isin(evs)]
    s = g.groupby("esik").apply(f1sayi)
    return float(s.idxmax()), float(s.max())


def f1_at(d, evs, faz, esik):
    g = d[(d.faz == faz) & (d.esik == esik) & d.evid.isin(evs)]
    return f1sayi(g)


def boot_f1(d, evs, faz, esik, idx):
    g = d[(d.faz == faz) & (d.esik == esik)].set_index("evid").reindex(evs).fillna(0)
    T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
    return 2 * T / np.maximum(2 * T + FP + FN, 1)
