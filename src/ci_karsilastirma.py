"""WP3/WP5: event-level bootstrap confidence intervals and paired differences on the test split.

Models: 6 pretrained SeisBench models, CRNN v3, PhaseNet-STEAD fine-tuned (ft2). Threshold 0.3,
tolerances P 0.5 s / S 1.0 s. Per event we count TP, FP, FN for P and S; F1 = 2TP/(2TP+FP+FN).
Bootstrap resamples EVENTS (1000x, seed 42); paired differences use the same resamples.

Usage (project root): python src/ci_karsilastirma.py
Output: sonuclar/ci_test_f1.csv, ci_test_farklar.csv, ci_test_olay_sayilari.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
import faz_benchmark as fb  # noqa: E402
import on_deneme as od  # noqa: E402
from crnn_model import FazCRNN  # noqa: E402

SONUC, MODEL_DIR = od.SONUC, eg.MODEL_DIR
os.chdir(od.KOK)
ESIK = 0.3


def say(ref: pd.DataFrame, pk: pd.DataFrame) -> dict:
    k, fp = od.eslestir(ref, pk)
    d = pd.DataFrame(k)
    out = {}
    for f in ("P", "S"):
        x = d[d.faz == f]
        out[f] = (int(x.tp.sum()), int(fp[f]), int(len(x) - x.tp.sum()))
    return out


def main() -> None:
    import seisbench.models as sbm
    izler = eg.izleri_yukle("test")
    evler = sorted({d["evid"] for d in izler})
    satirlar = []

    # fine-tuned / scratch models on the pre-built traces
    adaylar = {"CRNN-v3": FazCRNN(),
               "PhaseNet-STEAD-FT": eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))}
    agirlik = {"CRNN-v3": "crnn_v3.pt", "PhaseNet-STEAD-FT": "pn_stead_ft2.pt"}
    for ad, m in adaylar.items():
        m.load_state_dict(torch.load(MODEL_DIR / agirlik[ad]))
        m.eval()
        for ev in evler:
            g = [d for d in izler if d["evid"] == ev]
            pk = pd.concat([eg.cikarim(m, d, ESIK) for d in g], ignore_index=True)
            ref = pd.concat([d["ref"] for d in g], ignore_index=True)
            for f, (tp, fp, fn) in say(ref, pk).items():
                satirlar.append({"model": ad, "evid": ev, "faz": f, "TP": tp, "FP": fp, "FN": fn})

    # pretrained models: same refs, classify on the event stream
    ko = od.ko_istasyonlari()
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    ref_tum = pd.read_csv(SONUC / "olcek_referans.csv")
    akis = {}
    for o in bol[bol.bolme == "test"].itertuples():
        r = ref_tum[ref_tum.evid == o.evid]
        if r.empty:
            continue
        st, r = fb.olay_akis(o.evid, o, r.assign(zaman=r.zaman.map(UTCDateTime)), ko)
        if len(st) and len(r):
            akis[o.evid] = (st, r)
    for mimari, w in od.MODELLER:
        ad = f"{mimari}-{w}"
        m = getattr(sbm, mimari).from_pretrained(w)
        m.eval()
        for ev, (st, ref) in akis.items():
            c = m.classify(st.copy(), P_threshold=ESIK, S_threshold=ESIK)
            pk = pd.DataFrame([{"istasyon": p.trace_id.split(".")[1], "faz": p.phase,
                                "zaman": p.peak_time} for p in c.picks],
                              columns=["istasyon", "faz", "zaman"])
            for f, (tp, fp, fn) in say(ref, pk).items():
                satirlar.append({"model": ad, "evid": ev, "faz": f, "TP": tp, "FP": fp, "FN": fn})

    d = pd.DataFrame(satirlar)
    d.to_csv(SONUC / "ci_test_olay_sayilari.csv", index=False)
    ortak = sorted(set.intersection(*[set(g.evid) for _, g in d.groupby("model")]))
    d = d[d.evid.isin(ortak)]
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(ortak), size=(1000, len(ortak)))
    sonuc, farklar = [], []
    f1 = {}
    for (model, faz), g in d.groupby(["model", "faz"]):
        g = g.set_index("evid").loc[ortak]
        tp, fp, fn = g.TP.values, g.FP.values, g.FN.values
        T, FP, FN = tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)
        b = 2 * T / np.maximum(2 * T + FP + FN, 1)
        f1[(model, faz)] = b
        punkt = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
        sonuc.append({"model": model, "faz": faz, "olay": len(ortak), "referans": int(tp.sum() + fn.sum()),
                      "F1": round(punkt, 3), "ci_lo": round(np.quantile(b, .025), 3),
                      "ci_hi": round(np.quantile(b, .975), 3)})
    pd.DataFrame(sonuc).to_csv(SONUC / "ci_test_f1.csv", index=False)
    for faz in ("P", "S"):
        for a in ("CRNN-v3", "PhaseNet-STEAD-FT"):
            for model in sorted({m for m, _ in f1}):
                if model == a:
                    continue
                df_ = f1[(a, faz)] - f1[(model, faz)]
                farklar.append({"faz": faz, "A": a, "B": model, "dF1_A_minus_B": round(df_.mean(), 3),
                                "ci_lo": round(np.quantile(df_, .025), 3),
                                "ci_hi": round(np.quantile(df_, .975), 3),
                                "A_better_share": round((df_ > 0).mean(), 3)})
    pd.DataFrame(farklar).to_csv(SONUC / "ci_test_farklar.csv", index=False)
    print(pd.DataFrame(sonuc).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    main()
