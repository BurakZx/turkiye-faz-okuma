"""With/without comparison of the second source (EIDA federator, networks HL/GE/HT) on fixed test events.

Models (PhaseNet-STEAD FT-w5 recipe, seed 42): E0 = trained on KOERI only (`pn_stead_ft_w5`), E1 = trained on
KOERI + second source (`pn_stead_ft_w5_B`). Thresholds per phase are chosen on validation only:
E0 on the KOERI val split, E1 on the KOERI val + second-source val (the data it was trained for).
Test sets: KOERI test events (does adding B help or hurt?) and second-source test records (new coverage).
Event-level bootstrap (1000x, seed 42), paired difference E1 - E0. Leakage check: split event sets disjoint.

Usage (project root): python src/ikinci_karsilastirma.py
Output: sonuclar/ikinci_karsilastirma.csv, ikinci_karsilastirma_farklar.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import on_deneme as od  # noqa: E402

os.chdir(od.KOK)
GRID = [round(x, 2) for x in np.arange(0.05, 0.71, 0.05)]


def sayim(m, izler, model, bolme, kume):
    out = []
    for ev in sorted({d["evid"] for d in izler}):
        g = [d for d in izler if d["evid"] == ev]
        pk = pd.concat([eg.cikarim(m, d, GRID[0]) for d in g], ignore_index=True)
        ref = pd.concat([d["ref"] for d in g], ignore_index=True)
        for t in GRID:
            k, fp = od.eslestir(ref, pk[pk.p >= t])
            d_ = pd.DataFrame(k)
            for f in ("P", "S"):
                x = d_[d_.faz == f]
                out.append({"model": model, "bolme": bolme, "kume": kume, "evid": ev, "esik": t, "faz": f,
                            "TP": int(x.tp.sum()), "FP": int(fp[f]), "FN": int(len(x) - x.tp.sum())})
    return out


def f1(g):
    return 2 * g.TP.sum() / max(2 * g.TP.sum() + g.FP.sum() + g.FN.sum(), 1)


def main() -> None:
    import seisbench.models as sbm
    bol = pd.read_csv(od.SONUC / "olcek_bolme.csv")
    ev = {b: set(bol[bol.bolme == b].evid) for b in ("train", "val", "test")}
    assert not (ev["train"] & ev["val"]) and not (ev["train"] & ev["test"]) and not (ev["val"] & ev["test"]), \
        "event leakage between splits"
    iz = {("K", b): eg.izleri_yukle(b) for b in ("val", "test")}
    iz |= {("B", b): eg.izleri_ikinci(b) for b in ("val", "test")}
    for (_, b), lst in iz.items():
        assert {d["evid"] for d in lst} <= ev[b], "record outside its event split"
    print("leakage check passed; records:", {k: len(v) for k, v in iz.items()}, flush=True)

    satir = []
    for ad, ck in (("E0-KOERI-only", "pn_stead_ft_w5.pt"), ("E1-KOERI+B", "pn_stead_ft_w5_B.pt")):
        m = eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        m.load_state_dict(torch.load(eg.MODEL_DIR / ck))
        m.eval()
        for (kume, b), lst in iz.items():
            satir += sayim(m, lst, ad, b, kume)
        print("done", ad, flush=True)
    d = pd.DataFrame(satir)
    sec = {}
    for ad in d.model.unique():
        val = d[(d.model == ad) & (d.bolme == "val")]
        if ad.startswith("E0"):
            val = val[val.kume == "K"]
        for fz in ("P", "S"):
            sk = val[val.faz == fz].groupby("esik").apply(f1)
            sec[(ad, fz)] = float(sk.idxmax())
    print("thresholds chosen on val:", sec)
    rng = np.random.default_rng(42)
    boot, sonuc, farklar = {}, [], []
    for kume in ("K", "B"):
        test = d[(d.bolme == "test") & (d.kume == kume)]
        evs = sorted(test.evid.unique())
        idx = rng.integers(0, len(evs), size=(1000, len(evs)))
        for ad in test.model.unique():
            for fz in ("P", "S"):
                g = test[(test.model == ad) & (test.faz == fz) & (test.esik == sec[(ad, fz)])].set_index("evid")
                g = g.reindex(evs).fillna(0)
                T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
                b = 2 * T / np.maximum(2 * T + FP + FN, 1)
                boot[(kume, ad, fz)] = b
                sonuc.append({"test_kume": kume, "model": ad, "faz": fz, "esik": sec[(ad, fz)], "olay": len(evs),
                              "referans": int(g.TP.sum() + g.FN.sum()), "F1": round(f1(g), 3),
                              "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
        for fz in ("P", "S"):
            df_ = boot[(kume, "E1-KOERI+B", fz)] - boot[(kume, "E0-KOERI-only", fz)]
            farklar.append({"test_kume": kume, "faz": fz, "dF1_E1_minus_E0": round(df_.mean(), 3),
                            "ci_lo": round(np.quantile(df_, .025), 3), "ci_hi": round(np.quantile(df_, .975), 3)})
    pd.DataFrame(sonuc).to_csv(od.SONUC / "ikinci_karsilastirma.csv", index=False)
    pd.DataFrame(farklar).to_csv(od.SONUC / "ikinci_karsilastirma_farklar.csv", index=False)
    print(pd.DataFrame(sonuc).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    main()
