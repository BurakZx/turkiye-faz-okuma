"""WP4/WP5: probability calibration and auto-accept thresholds for CRNN-v3 and PhaseNet-STEAD-FT-w5.

A pick is "correct" if the same station has a reference pick of the same phase within the tolerance
(P 0.5 s, S 1.0 s); picks at stations/phases without a reference are not labelled and are skipped
(same convention as the FP count in the benchmark). Per model and phase:
  - reliability table (10 equal-width probability bins) and ECE on val and on test,
  - auto-accept probability = lowest threshold (on val) whose accepted picks reach the target
    precision (0.90), with its test precision and the share of correct picks it auto-accepts.
Output: sonuclar/kalibrasyon_{guvenilirlik,kabul}.csv, modeller/kalibrasyon.json (thresholds for the service).

Usage (project root): python src/kalibrasyon.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import on_deneme as od  # noqa: E402
from crnn_model import FazCRNN  # noqa: E402

SONUC, MODEL_DIR = od.SONUC, eg.MODEL_DIR
os.chdir(od.KOK)
HEDEF = 0.90
MODELLER = {"crnn-v3": ("crnn", "crnn_v3.pt", {"P": 0.45, "S": 0.35}),
            "ft-w5": ("phasenet-stead", "pn_stead_ft_w5.pt", {"P": 0.20, "S": 0.10})}


def etiketle(pk: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Add column `dogru` (True/False) to picks at stations that have a reference of that phase."""
    satir = []
    for p in pk.itertuples():
        r = ref[(ref.istasyon == p.istasyon) & (ref.faz == p.faz)]
        if r.empty:
            continue
        fark = min(abs(float(p.zaman - x)) for x in r.zaman)
        satir.append({"faz": p.faz, "p": p.p, "dogru": fark <= od.TOLERANS[p.faz]})
    return pd.DataFrame(satir, columns=["faz", "p", "dogru"])


def ece(d: pd.DataFrame, n_bin: int = 10):
    bins = np.linspace(0, 1, n_bin + 1)
    d = d.assign(bin=np.clip(np.digitize(d.p, bins) - 1, 0, n_bin - 1))
    t = d.groupby("bin").agg(n=("p", "size"), ort_p=("p", "mean"), dogruluk=("dogru", "mean")).reset_index()
    e = float((t.n * (t.ort_p - t.dogruluk).abs()).sum() / max(t.n.sum(), 1))
    return e, t


def main() -> None:
    import seisbench.models as sbm
    izler = {b: eg.izleri_yukle(b) for b in ("val", "test")}
    guv, kabul, json_cikti = [], [], {}
    for ad, (tur, dosya, esik) in MODELLER.items():
        m = FazCRNN() if tur == "crnn" else eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        m.load_state_dict(torch.load(MODEL_DIR / dosya))
        m.eval()
        et = {}
        for b in ("val", "test"):
            parcalar = []
            for ev in sorted({d["evid"] for d in izler[b]}):
                g = [d for d in izler[b] if d["evid"] == ev]
                pk = pd.concat([eg.cikarim(m, d, min(esik.values())) for d in g], ignore_index=True)
                ref = pd.concat([d["ref"] for d in g], ignore_index=True)
                # keep only picks above the model's operating threshold of their phase
                pk = pk[[(r.p >= esik[r.faz]) for r in pk.itertuples()]]
                parcalar.append(etiketle(pk, ref))
            et[b] = pd.concat(parcalar, ignore_index=True)
        json_cikti[ad] = {}
        for faz in ("P", "S"):
            v, t = et["val"][et["val"].faz == faz], et["test"][et["test"].faz == faz]
            for b, d in (("val", v), ("test", t)):
                e, tab = ece(d)
                guv.append(tab.assign(model=ad, faz=faz, bolme=b, ECE=round(e, 3)))
            # lowest val threshold with precision >= HEDEF among accepted picks (n >= 20)
            sec = None
            for thr in np.arange(esik[faz], 1.0, 0.01):
                a = v[v.p >= thr]
                if len(a) >= 20 and a.dogru.mean() >= HEDEF:
                    sec = round(float(thr), 2)
                    break
            satir = {"model": ad, "faz": faz, "hedef_precision": HEDEF, "kabul_esigi": sec,
                     "val_picks": len(v), "val_precision_tumu": round(v.dogru.mean(), 3),
                     "ECE_val": round(ece(v)[0], 3), "ECE_test": round(ece(t)[0], 3)}
            if sec is not None:
                a_t = t[t.p >= sec]
                satir |= {"test_kabul_n": len(a_t),
                          "test_kabul_precision": round(a_t.dogru.mean(), 3) if len(a_t) else None,
                          "test_dogru_payi_otomatik": round(len(a_t[a_t.dogru]) / max(t.dogru.sum(), 1), 3)}
            kabul.append(satir)
            json_cikti[ad][faz] = sec
        print("done", ad, flush=True)
    pd.concat(guv).to_csv(SONUC / "kalibrasyon_guvenilirlik.csv", index=False)
    kd = pd.DataFrame(kabul)
    kd.to_csv(SONUC / "kalibrasyon_kabul.csv", index=False)
    (MODEL_DIR / "kalibrasyon.json").write_text(json.dumps(json_cikti, indent=1))
    print(kd.to_string(index=False))


if __name__ == "__main__":
    main()
