"""WP3/WP5: fair comparison with per-model, per-phase thresholds chosen on VAL, then test bootstrap CIs.

For every model we pick each phase's threshold (grid 0.05-0.70) that maximises pooled val F1, apply it
to the test split and bootstrap over test events (1000x, seed 42), incl. paired differences.
Models: 6 pretrained, CRNN-v3, PhaseNet-STEAD fine-tuned with weights 20 and 5.

Usage (project root): python src/ci_val_esik.py
Output: sonuclar/ci_valesik_esikler.csv, ci_valesik_f1.csv, ci_valesik_farklar.csv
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
GRID = [round(x, 2) for x in np.arange(0.05, 0.71, 0.05)]
QA = "--qa" in sys.argv  # evaluate only on references passing sonuclar/referans_qa_otomatik.csv
SFX = "_qa" if QA else ""


def say(ref, pk):
    if len(ref) == 0:  # every reference of this event was filtered out (QA mode)
        return {"P": (0, 0, 0), "S": (0, 0, 0)}
    k, fp = od.eslestir(ref, pk)
    d = pd.DataFrame(k)
    return {f: (int(d[d.faz == f].tp.sum()), int(fp[f]), int((d.faz == f).sum() - d[d.faz == f].tp.sum()))
            for f in ("P", "S")}


def sayimlar(pk_olay: dict, ref_olay: dict, model: str, bolme: str) -> list[dict]:
    out = []
    for ev, pk in pk_olay.items():
        for t in GRID:
            for f, (tp, fp, fn) in say(ref_olay[ev], pk[pk.p >= t]).items():
                out.append({"model": model, "bolme": bolme, "evid": ev, "esik": t, "faz": f,
                            "TP": tp, "FP": fp, "FN": fn})
    return out


def torch_pk(m, izler):
    pk, ref = {}, {}
    for ev in sorted({d["evid"] for d in izler}):
        g = [d for d in izler if d["evid"] == ev]
        pk[ev] = pd.concat([eg.cikarim(m, d, GRID[0]) for d in g], ignore_index=True)
        ref[ev] = pd.concat([d["ref"] for d in g], ignore_index=True)
    return pk, ref


def pretrained_akis(bolme: str, ko, bol, ref_tum):
    akis = {}
    for o in bol[bol.bolme == bolme].itertuples():
        r = ref_tum[ref_tum.evid == o.evid]
        if r.empty:
            continue
        st, r = fb.olay_akis(o.evid, o, r.assign(zaman=r.zaman.map(UTCDateTime)), ko)
        if len(st) and len(r):
            akis[o.evid] = (st, r)
    return akis


def pretrained_pk(m, akis):
    pk, ref = {}, {}
    for ev, (st, r) in akis.items():
        c = m.classify(st.copy(), P_threshold=GRID[0], S_threshold=GRID[0])
        pk[ev] = pd.DataFrame([{"istasyon": p.trace_id.split(".")[1], "faz": p.phase,
                                "zaman": p.peak_time, "p": float(p.peak_value)} for p in c.picks],
                              columns=["istasyon", "faz", "zaman", "p"])
        ref[ev] = r
    return pk, ref


def main() -> None:
    import seisbench.models as sbm
    izler = {b: eg.izleri_yukle(b) for b in ("val", "test")}
    ko = od.ko_istasyonlari()
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    ref_tum = pd.read_csv(SONUC / "olcek_referans.csv")
    akis = {b: pretrained_akis(b, ko, bol, ref_tum) for b in ("val", "test")}
    if QA:  # drop references that fail the automatic onset check (picks without QA info are kept)
        qa = pd.read_csv(SONUC / "referans_qa_otomatik.csv")
        kotu = set(map(tuple, qa[~qa.onset_ok][["evid", "istasyon", "faz"]].values))

        def temiz(r):
            return r[[(e, s, f) not in kotu for e, s, f in zip(r.evid, r.istasyon, r.faz)]]
        for b in ("val", "test"):
            for d in izler[b]:
                d["ref"] = temiz(d["ref"])
            akis[b] = {ev: (st, temiz(r)) for ev, (st, r) in akis[b].items()}
            print(f"QA filter {b}: references left {sum(len(d['ref']) for d in izler[b])}", flush=True)
    satir = []

    for ad, m, w in [("CRNN-v3", FazCRNN(), "crnn_v3.pt"),
                     ("PhaseNet-STEAD-FT-w20", eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead")), "pn_stead_ft2.pt"),
                     ("PhaseNet-STEAD-FT-w5", eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead")), "pn_stead_ft_w5.pt")]:
        m.load_state_dict(torch.load(MODEL_DIR / w))
        m.eval()
        for b in ("val", "test"):
            pk, ref = torch_pk(m, izler[b])
            satir += sayimlar(pk, ref, ad, b)
        print("done", ad, flush=True)
    for mimari, w in od.MODELLER:
        ad = f"{mimari}-{w}"
        m = getattr(sbm, mimari).from_pretrained(w)
        m.eval()
        for b in ("val", "test"):
            pk, ref = pretrained_pk(m, akis[b])
            satir += sayimlar(pk, ref, ad, b)
        print("done", ad, flush=True)

    d = pd.DataFrame(satir)
    modeller = sorted(d.model.unique())
    # thresholds from val
    f1 = lambda g: 2 * g.TP.sum() / max(2 * g.TP.sum() + g.FP.sum() + g.FN.sum(), 1)
    sec = []
    for (mo, fz), g in d[d.bolme == "val"].groupby(["model", "faz"]):
        sk = g.groupby("esik").apply(f1)
        sec.append({"model": mo, "faz": fz, "esik": float(sk.idxmax()), "val_F1": round(float(sk.max()), 3)})
    sec = pd.DataFrame(sec)
    sec.to_csv(SONUC / f"ci_valesik_esikler{SFX}.csv", index=False)

    test = d[d.bolme == "test"].merge(sec[["model", "faz", "esik"]], on=["model", "faz", "esik"])
    ortak = sorted(set.intersection(*[set(g.evid) for _, g in test.groupby("model")]))
    test = test[test.evid.isin(ortak)]
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(ortak), size=(1000, len(ortak)))
    boot, sonuc = {}, []
    for (mo, fz), g in test.groupby(["model", "faz"]):
        g = g.set_index("evid").loc[ortak]
        T, FP, FN = g.TP.values[idx].sum(1), g.FP.values[idx].sum(1), g.FN.values[idx].sum(1)
        b = 2 * T / np.maximum(2 * T + FP + FN, 1)
        boot[(mo, fz)] = b
        sonuc.append({"model": mo, "faz": fz, "esik_val": float(g.esik.iloc[0]), "olay": len(ortak),
                      "F1": round(f1(g), 3), "ci_lo": round(np.quantile(b, .025), 3),
                      "ci_hi": round(np.quantile(b, .975), 3)})
    pd.DataFrame(sonuc).to_csv(SONUC / f"ci_valesik_f1{SFX}.csv", index=False)
    farklar = []
    for fz in ("P", "S"):
        for a in ("PhaseNet-STEAD-FT-w5", "CRNN-v3"):
            for mo in modeller:
                if mo == a:
                    continue
                df_ = boot[(a, fz)] - boot[(mo, fz)]
                farklar.append({"faz": fz, "A": a, "B": mo, "dF1": round(df_.mean(), 3),
                                "ci_lo": round(np.quantile(df_, .025), 3),
                                "ci_hi": round(np.quantile(df_, .975), 3)})
    pd.DataFrame(farklar).to_csv(SONUC / f"ci_valesik_farklar{SFX}.csv", index=False)
    print(sec.to_string(index=False))
    print(pd.DataFrame(sonuc).to_string(index=False))
    print(pd.DataFrame(farklar).to_string(index=False))


if __name__ == "__main__":
    main()
