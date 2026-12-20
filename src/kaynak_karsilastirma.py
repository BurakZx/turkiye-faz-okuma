"""With/without comparison of the additional KOERI sets (and TU) on fixed test sets.

Models are PhaseNet-STEAD FT-w5 recipe runs (seed 42) that differ only in the training data:
  M0 pn_stead_ft_w5 (KOERI 2020-2025 M>=4.5 only), M1 +y2010, M2 +m40, M3 +y2010+m40, M4 +y2010+m40+tu.
Test sets: A test (old KOERI test, 65 events), y2010 final_test, m40 final_test (events fixed by hash before the
download; never used for any choice). Per-phase thresholds are chosen on the validation data of EACH model's own
training composition (A val + val of its added sources), never on test. Event-level bootstrap (1000x, seed 42),
paired differences versus M0 and M3 versus M1/M2. Leakage check: split event sets are disjoint across A and the new sets.

Usage (project root): python src/kaynak_karsilastirma.py
        [--modeller "M0:pn_stead_ft_w5:,M1:pn_M1_y2010:y2010,..."]
Output: sonuclar/kaynak_karsilastirma.csv, kaynak_karsilastirma_farklar.csv
"""
from __future__ import annotations

import argparse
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
# finer at the low end: the weighted loss pushes S probabilities below 0.1 for models trained on more data,
# and a grid starting at 0.05 / 0.10 made them look worse than they are (checked on the first run)
GRID = sorted({0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
               0.60, 0.70})
VARSAYILAN = "M0:pn_stead_ft_w5:,M1:pn_M1_y2010:y2010,M2:pn_M2_m40:m40,M3:pn_M3_y2010_m40:y2010+m40," \
             "M4:pn_M4_all:y2010+m40+tu"


def sayim(m, izler, model, kume, bolme):
    out = []
    for ev in sorted({d["evid"] for d in izler}):
        g = [d for d in izler if d["evid"] == ev]
        pk = pd.concat([eg.cikarim(m, d, GRID[0]) for d in g], ignore_index=True)
        ref = pd.concat([d["ref"] for d in g], ignore_index=True)
        for t in GRID:
            k, fp = od.eslestir(ref, pk[pk.p >= t])
            dk = pd.DataFrame(k)
            for f in ("P", "S"):
                x = dk[dk.faz == f]
                out.append({"model": model, "kume": kume, "bolme": bolme, "evid": ev, "esik": t, "faz": f,
                            "TP": int(x.tp.sum()), "FP": int(fp[f]), "FN": int(len(x) - x.tp.sum())})
    return out


def f1(g):
    return 2 * g.TP.sum() / max(2 * g.TP.sum() + g.FP.sum() + g.FN.sum(), 1)


def main() -> None:
    import seisbench.models as sbm
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeller", default=VARSAYILAN)
    a = ap.parse_args()
    cfg = []
    for s in a.modeller.split(","):
        ad, ck, kay = s.split(":")
        if (eg.MODEL_DIR / f"{ck}.pt").exists():
            cfg.append((ad, ck, [x for x in kay.split("+") if x]))
        else:
            print("checkpoint missing, skipped:", ad, ck, flush=True)

    # leakage check across the main split and the new sets (event ids must never repeat across splits)
    bol = pd.read_csv(od.SONUC / "olcek_bolme.csv")
    gorulen = {}
    for b in ("train", "val", "test"):
        for e in bol[bol.bolme == b].evid:
            gorulen[e] = f"A_{b}"
    for et in ("y2010", "m40"):
        kat = pd.read_csv(od.SONUC / f"ek_{et}_katalog.csv")
        for e, b in zip(kat.evid, kat.bolme):
            assert e not in gorulen, f"event {e} of set {et} already used in {gorulen[e]}"
            gorulen[e] = f"{et}_{b}"
    print("leakage check passed (no event in two different sets or splits)", flush=True)

    test_setleri = {"A": eg.izleri_yukle("test"), "y2010": eg.izleri_ek("y2010", "test"),
                    "m40": eg.izleri_ek("m40", "test")}
    val_havuz = {"A": eg.izleri_yukle("val"), "y2010": eg.izleri_ek("y2010", "val"),
                 "m40": eg.izleri_ek("m40", "val"), "tu": eg.izleri_tu("val")}
    satir = []
    for ad, ck, kay in cfg:
        m = eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        m.load_state_dict(torch.load(eg.MODEL_DIR / f"{ck}.pt"))
        m.eval()
        for kume in ["A"] + kay:
            if kume in val_havuz and val_havuz[kume]:
                satir += sayim(m, val_havuz[kume], ad, kume, "val")
        for kume, lst in test_setleri.items():
            satir += sayim(m, lst, ad, kume, "test")
        print("done", ad, flush=True)
    d = pd.DataFrame(satir)
    sec = {}
    for ad, _, kay in cfg:
        v = d[(d.model == ad) & (d.bolme == "val") & d.kume.isin(["A"] + kay)]
        for fz in ("P", "S"):
            sk = v[v.faz == fz].groupby("esik").apply(f1)
            sec[(ad, fz)] = float(sk.idxmax())
    print("thresholds chosen on val:", sec, flush=True)

    rng = np.random.default_rng(42)
    boot, sonuc, farklar = {}, [], []
    for kume in test_setleri:
        test = d[(d.bolme == "test") & (d.kume == kume)]
        evs = sorted(test.evid.unique())
        idx = rng.integers(0, len(evs), size=(1000, len(evs)))
        for ad, _, _ in cfg:
            for fz in ("P", "S"):
                g = test[(test.model == ad) & (test.faz == fz) & (test.esik == sec[(ad, fz)])].set_index("evid")
                g = g.reindex(evs).fillna(0)
                T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
                b = 2 * T / np.maximum(2 * T + FP + FN, 1)
                boot[(kume, ad, fz)] = b
                sonuc.append({"test_kume": kume, "model": ad, "faz": fz, "esik": sec[(ad, fz)], "olay": len(evs),
                              "referans": int(g.TP.sum() + g.FN.sum()), "F1": round(f1(g), 3),
                              "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
        adlar = [c[0] for c in cfg]
        for fz in ("P", "S"):
            for x, y in [(p, "M0") for p in adlar if p != "M0"] + [("M3", "M1"), ("M3", "M2"), ("M4", "M3")]:
                if x in adlar and y in adlar:
                    df_ = boot[(kume, x, fz)] - boot[(kume, y, fz)]
                    farklar.append({"test_kume": kume, "faz": fz, "A": x, "B": y, "dF1": round(df_.mean(), 3),
                                    "ci_lo": round(np.quantile(df_, .025), 3), "ci_hi": round(np.quantile(df_, .975), 3)})
    pd.DataFrame(sonuc).to_csv(od.SONUC / "kaynak_karsilastirma.csv", index=False)
    pd.DataFrame(farklar).to_csv(od.SONUC / "kaynak_karsilastirma_farklar.csv", index=False)
    print(pd.DataFrame(sonuc).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    main()
