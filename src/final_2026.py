"""Frozen-model protocol: thresholds on validation, then ONE evaluation on the pristine 2026 set.

Step 1  --esik: for every frozen model (6 untrained SeisBench models, PhaseNet FT-w5 M3f seeds, CRNN M3f seeds)
        choose the per-phase threshold on VALIDATION data only (old val + y2010 val + m40 val), write
        sonuclar/final_esikler.json.
Step 2  --degerlendir: evaluate all models once on the 2026 events (`ek_y2026`, never used for any choice).
        Refuses to run a second time (lock file sonuclar/final_2026_KILIT) and when a checkpoint is missing.
        Writes final_2026_f1.csv (F1 with event-bootstrap CIs per model/seed and per model group = mean over
        seeds) and final_2026_farklar.csv (paired group differences, same resamples).

Usage (project root): python src/final_2026.py --esik
                      python src/final_2026.py --degerlendir
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import Stream, Trace, UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import on_deneme as od  # noqa: E402
from crnn_model import FazCRNN  # noqa: E402

os.chdir(od.KOK)
SONUC, MODEL_DIR = od.SONUC, eg.MODEL_DIR
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU when run with .venv-gpu
if CIHAZ.type == "cuda":
    torch.set_num_threads(2)
GRID = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
        0.60, 0.70]
KILIT = SONUC / "final_2026_KILIT"
ESIK_JSON = SONUC / "final_esikler.json"
SEEDS_PN = {"s42": "pn_M3f", "s1": "pn_M3f_s1", "s2": "pn_M3f_s2"}
SEEDS_CR = {"s42": "crnn_M3f_s42", "s1": "crnn_M3f_s1", "s2": "crnn_M3f_s2"}


def model_listesi():
    """name -> (group, kind, checkpoint or (arch, weights))."""
    m = {f"{a}-{w}": (f"{a}-{w}", "sb", (a, w)) for a, w in od.MODELLER}
    m |= {f"FT-M3f-{s}": ("FT-M3f", "pn", c) for s, c in SEEDS_PN.items()}
    m |= {f"CRNN-M3f-{s}": ("CRNN-M3f", "crnn", c) for s, c in SEEDS_CR.items()}
    return m


def yukle(kind, ref):
    import seisbench.models as sbm
    if kind == "sb":
        m = getattr(sbm, ref[0]).from_pretrained(ref[1])
    else:
        m = FazCRNN() if kind == "crnn" else eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        m.load_state_dict(torch.load(MODEL_DIR / f"{ref}.pt", map_location="cpu"))
    m.eval()
    return m.to(CIHAZ)


def tahmin(kind, m, d, esik):
    """Picks of one trace item as DataFrame(istasyon, faz, zaman, p) with probability >= esik."""
    if kind != "sb":
        return eg.cikarim(m, d, esik)
    tr = [Trace(d["x"][i].astype("float32"), header={"network": "XX", "station": d["sta"], "location": "",
                                                       "channel": f"HH{c}", "sampling_rate": eg.HZ,
                                                       "starttime": d["bas"]}) for i, c in enumerate("ZNE")]
    c = m.classify(Stream(tr), P_threshold=esik, S_threshold=esik)
    return pd.DataFrame([{"istasyon": p.trace_id.split(".")[1], "faz": p.phase, "zaman": p.peak_time,
                          "p": float(p.peak_value)} for p in c.picks], columns=["istasyon", "faz", "zaman", "p"])


def sayim(kind, m, izler):
    """Per-event TP/FP/FN for every grid threshold and phase."""
    out = []
    for ev in sorted({d["evid"] for d in izler}):
        g = [d for d in izler if d["evid"] == ev]
        pk = pd.concat([tahmin(kind, m, d, GRID[0]) for d in g], ignore_index=True)
        ref = pd.concat([d["ref"] for d in g], ignore_index=True)
        for t in GRID:
            k, fp = od.eslestir_hizli(ref, pk[pk.p >= t])
            dk = pd.DataFrame(k)
            for f in ("P", "S"):
                x = dk[dk.faz == f] if len(dk) else dk
                tp = int(x.tp.sum()) if len(x) else 0
                out.append({"evid": ev, "esik": t, "faz": f, "TP": tp, "FP": int(fp[f]),
                            "FN": int(len(x) - tp) if len(x) else 0})
    return pd.DataFrame(out)


def f1(g):
    return 2 * g.TP.sum() / max(2 * g.TP.sum() + g.FP.sum() + g.FN.sum(), 1)


def esik_sec():
    val = eg.izleri_yukle("val") + eg.izleri_ek("y2010", "val") + eg.izleri_ek("m40", "val")
    print("validation items:", len(val), flush=True)
    sec = {}
    for ad, (grp, kind, ref) in model_listesi().items():
        if kind != "sb" and not (MODEL_DIR / f"{ref}.pt").exists():
            print("checkpoint missing, skipped:", ad, flush=True)
            continue
        d = sayim(kind, yukle(kind, ref), val)
        sec[ad] = {fz: float(d[d.faz == fz].groupby("esik").apply(f1).idxmax()) for fz in ("P", "S")}
        print(ad, sec[ad], flush=True)
    ESIK_JSON.write_text(json.dumps(sec, indent=1))


def degerlendir(probe=False):
    """probe=True: dry run of the SAME code path on the y2010 validation items (no lock, files named final_probe_*),
    to make sure the one-time 2026 run cannot fail for technical reasons after the lock is set."""
    if KILIT.exists() and not probe:
        sys.exit("final_2026_KILIT exists: the 2026 evaluation was already done; it must not be repeated.")
    sec = json.loads(ESIK_JSON.read_text())
    eksik = [a for a in model_listesi() if a not in sec]
    if eksik:
        sys.exit(f"thresholds missing for {eksik}: run --esik after all seeds are trained")
    test = eg.izleri_ek("y2010", "val") if probe else eg.izleri_ek("y2026", "test")
    onek = "final_probe" if probe else "final_2026"
    print("items:", len(test), "events:", len({d['evid'] for d in test}), "probe" if probe else "PRISTINE 2026", flush=True)
    if not probe:
        KILIT.write_text("evaluation started; do not repeat\n")  # set before looking at any result
    rng = np.random.default_rng(42)
    evs = sorted({d["evid"] for d in test})
    idx = rng.integers(0, len(evs), size=(2000, len(evs)))
    boot, satir = {}, []
    for ad, (grp, kind, ref) in model_listesi().items():
        d = sayim(kind, yukle(kind, ref), test)
        for fz in ("P", "S"):
            g = d[(d.faz == fz) & (d.esik == min(GRID, key=lambda t: abs(t - sec[ad][fz])))].set_index("evid")
            g = g.reindex(evs).fillna(0)
            T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
            b = 2 * T / np.maximum(2 * T + FP + FN, 1)
            boot[(ad, fz)] = b
            satir.append({"model": ad, "group": grp, "faz": fz, "esik": sec[ad][fz], "olay": len(evs),
                          "referans": int(g.TP.sum() + g.FN.sum()), "F1": round(f1(g), 3),
                          "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
        print("evaluated", ad, flush=True)
    t = pd.DataFrame(satir)
    grup_boot = {}
    for grp in t.group.unique():
        for fz in ("P", "S"):
            adlar = t[(t.group == grp) & (t.faz == fz)].model
            b = np.mean([boot[(a, fz)] for a in adlar], axis=0)
            grup_boot[(grp, fz)] = b
            satir.append({"model": f"{grp} (mean over {len(adlar)})", "group": grp, "faz": fz, "esik": np.nan,
                          "olay": len(evs), "referans": int(t[(t.model == list(adlar)[0]) & (t.faz == fz)].referans.iloc[0]),
                          "F1": round(float(np.mean([t[(t.model == a) & (t.faz == fz)].F1.iloc[0] for a in adlar])), 3),
                          "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
    pd.DataFrame(satir).to_csv(SONUC / f"{onek}_f1.csv", index=False)
    farklar = []
    for fz in ("P", "S"):
        untrained = [g for g in t.group.unique() if g.startswith(("PhaseNet", "EQTransformer"))]
        for a, b_ in [("CRNN-M3f", "FT-M3f")] + [("CRNN-M3f", g) for g in untrained] + [("FT-M3f", g) for g in untrained]:
            df_ = grup_boot[(a, fz)] - grup_boot[(b_, fz)]
            farklar.append({"faz": fz, "A": a, "B": b_, "dF1": round(df_.mean(), 3),
                            "ci_lo": round(np.quantile(df_, .025), 3), "ci_hi": round(np.quantile(df_, .975), 3)})
    pd.DataFrame(farklar).to_csv(SONUC / f"{onek}_farklar.csv", index=False)
    print(pd.DataFrame(satir).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--esik", action="store_true")
    ap.add_argument("--degerlendir", action="store_true")
    ap.add_argument("--probe", action="store_true", help="dry run on y2010 validation items, no lock")
    a = ap.parse_args()
    if a.esik:
        esik_sec()
    elif a.degerlendir or a.probe:
        degerlendir(probe=a.probe)
    else:
        ap.error("give --esik or --degerlendir")
