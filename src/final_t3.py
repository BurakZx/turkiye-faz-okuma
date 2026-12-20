"""Round 2: ONE evaluation of all frozen models on the new pristine test set t3c (round 3; lock file final_t3_KILIT).
Models and thresholds come from sonuclar/tur2/final_modeller.json (written by tur2_dondur.py BEFORE this run).
  --probe : dry run of the same code path on validation events (no lock, files named t35probe_*).
  --degerlendir : the real, single evaluation.
Usage: gpu-lock .venv-gpu/bin/python src/final_t35.py --probe | --degerlendir"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import final_2026 as fi  # noqa: E402
import tur2_modeller as tm  # noqa: E402
import tur2_ortak as o  # noqa: E402

SON = fi.SONUC
KILIT = SON / "final_t3_KILIT"
SPEC = SON / "tur3" / "final_modeller.json"


def model_yukle(spec):
    if spec["tur"] == "sb":
        return "sb", fi.yukle("sb", tuple(spec["ref"]))
    if spec["tur"] == "r1":  # round-1 frozen checkpoint
        grp, kind, ref = fi.model_listesi()[spec["ref"]]
        return kind, fi.yukle(kind, ref)
    return "x", tm.kur(spec["ref"]).to(fi.CIHAZ).eval()


def main(probe):
    if KILIT.exists() and not probe:
        sys.exit("final_t3_KILIT exists: the evaluation was already done; it must not be repeated.")
    specler = json.loads(SPEC.read_text())
    if probe:
        izler = [d for d in o.val_izler() if o.yarim(d["evid"]) == "V2"][:120]
        onek = "t3probe"
    else:
        izler = eg.izleri_ek("t3c", "test")
        onek = "t3"
        KILIT.write_text("evaluation started; do not repeat\n")  # before looking at any result
    evs = sorted({d["evid"] for d in izler})
    print("items:", len(izler), "events:", len(evs), "probe" if probe else "PRISTINE t35", flush=True)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(evs), size=(2000, len(evs)))
    boot, satir = {}, []
    import torch
    for s in specler:
        kind, m = model_yukle(s)
        with torch.no_grad():
            d = fi.sayim(kind, m, izler)
        for fz in ("P", "S"):
            es = min(fi.GRID, key=lambda t: abs(t - s["esik"][fz]))
            g = d[(d.faz == fz) & (d.esik == es)].set_index("evid").reindex(evs).fillna(0)
            T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
            b = 2 * T / np.maximum(2 * T + FP + FN, 1)
            boot[(s["name"], fz)] = b
            satir.append({"model": s["name"], "group": s["group"], "faz": fz, "esik": s["esik"][fz], "olay": len(evs),
                          "referans": int(g.TP.sum() + g.FN.sum()), "F1": round(o.f1sayi(g), 3),
                          "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
        print("evaluated", s["name"], flush=True)
        del m
    t = pd.DataFrame(satir)
    grup_boot = {}
    for grp in t.group.unique():
        for fz in ("P", "S"):
            adlar = list(t[(t.group == grp) & (t.faz == fz)].model)
            b = np.mean([boot[(a, fz)] for a in adlar], axis=0)
            grup_boot[(grp, fz)] = b
            satir.append({"model": f"{grp} (mean over {len(adlar)})", "group": grp, "faz": fz, "esik": np.nan, "olay": len(evs),
                          "referans": int(t[(t.model == adlar[0]) & (t.faz == fz)].referans.iloc[0]),
                          "F1": round(float(np.mean([t[(t.model == a) & (t.faz == fz)].F1.iloc[0] for a in adlar])), 3),
                          "ci_lo": round(np.quantile(b, .025), 3), "ci_hi": round(np.quantile(b, .975), 3)})
    pd.DataFrame(satir).to_csv(SON / f"{onek}_f1.csv", index=False)
    grplar = list(t.group.unique())
    yeni = [g for g in grplar if g.startswith("R3:")]
    karsi = ["PhaseNet-stead", "EQTransformer-instance", "EQTransformer-stead", "R2:CRNN-S3"]
    farklar = []
    for fz in ("S", "P"):
        sat_ = []
        for a in yeni:
            for b_ in karsi:
                if (a, fz) in grup_boot and (b_, fz) in grup_boot:
                    df_ = grup_boot[(a, fz)] - grup_boot[(b_, fz)]
                    p = 2 * min(float((df_ <= 0).mean()), float((df_ >= 0).mean()))
                    sat_.append({"faz": fz, "A": a, "B": b_, "dF1": round(df_.mean(), 3), "ci_lo": round(np.quantile(df_, .025), 3),
                                 "ci_hi": round(np.quantile(df_, .975), 3), "p": max(p, 1 / len(df_)), "_d": df_})
        m_ = len(sat_)
        sira_ = sorted(range(m_), key=lambda i: sat_[i]["p"])
        onceki = 0.0
        for r_, i_ in enumerate(sira_):  # Holm step-down adjusted p values
            onceki = max(onceki, min(1.0, (m_ - r_) * sat_[i_]["p"]))
            sat_[i_]["p_holm"] = round(onceki, 4)
        for x in sat_:
            d_ = x.pop("_d")
            x["ci_lo_duz"] = round(np.quantile(d_, .025 / max(m_, 1)), 3)
            x["ci_hi_duz"] = round(np.quantile(d_, 1 - .025 / max(m_, 1)), 3)
            x["p"] = round(x["p"], 4)
        farklar += sat_
    pd.DataFrame(farklar).to_csv(SON / f"{onek}_farklar.csv", index=False)
    print(pd.DataFrame(satir).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--degerlendir", action="store_true")
    a = ap.parse_args()
    if not (a.probe or a.degerlendir):
        ap.error("give --probe or --degerlendir")
    main(a.probe)
