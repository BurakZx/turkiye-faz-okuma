"""WP3: train the CRNN on the KOERI/ISK/AFAD reference picks (train split) and evaluate on val/test.

Data: cached KOERI waveforms (veri/mseed) + reference picks (sonuclar/olcek_referans.csv), event split
from sonuclar/olcek_bolme.csv. Windows of 30 s at 100 Hz are cut at random offsets so each contains
the picks of that station that fall inside it. Labels: Gaussian (sigma 0.1 s) for P/S, noise = rest.
Loss: BilesikKayip (local-window soft-argmax time term, masking, warm-up) from crnn_model.py.
Evaluation: sliding windows (15 s stride, averaged), peak threshold 0.3, same matching/tolerances as
faz_benchmark.py (P 0.5 s, S 1.0 s), so numbers are comparable to benchmark_*_metrikler.csv.

Usage (project root):
    python src/egitim_crnn.py --epok 20 --ad crnn_v1
CPU only (the venv torch is CPU build); a GPU run must be wrapped in `gpu-lock`.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import Stream, UTCDateTime
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_deneme as od  # noqa: E402
from crnn_model import BilesikKayip, FazCRNN, PENCERE, gauss_etiket  # noqa: E402
from faz_benchmark import olay_akis  # noqa: E402

KOK, SONUC = od.KOK, od.SONUC
MODEL_DIR = KOK / "modeller"
HZ = 100.0
os.chdir(KOK)


def izleri_yukle(bolme: str):
    """List of dicts: {x: (3, n) float32, t_p, t_s: sample index or None, evid, sta, ref}."""
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    bol = bol[bol.bolme == bolme]
    ref_tum = pd.read_csv(SONUC / "olcek_referans.csv")
    ko = od.ko_istasyonlari()
    izler = []
    for o in bol.itertuples():
        r = ref_tum[ref_tum.evid == o.evid]
        if r.empty:
            continue
        r = r.assign(zaman=r.zaman.map(UTCDateTime))
        st, r = olay_akis(o.evid, o, r, ko)
        for sta in sorted(set(r.istasyon)):
            s = st.select(station=sta).copy()
            try:
                s.merge(method=1, fill_value=0)
                s.resample(HZ)
                bas = max(t.stats.starttime for t in s)
                son = min(t.stats.endtime for t in s)
                s.trim(bas, son)
                bilesen = {}
                for t in s:
                    bilesen[t.stats.channel[-1]] = t.data.astype(np.float32)
                z = bilesen.get("Z")
                n = bilesen.get("N", bilesen.get("1"))
                e = bilesen.get("E", bilesen.get("2"))
                if z is None or n is None or e is None:
                    continue
                L = min(len(z), len(n), len(e))
                x = np.stack([z[:L], n[:L], e[:L]])
            except Exception:
                continue
            rs = r[r.istasyon == sta]
            d = {"evid": o.evid, "sta": sta, "x": x, "bas": bas, "ref": rs, "t_p": None, "t_s": None}
            for f, key in (("P", "t_p"), ("S", "t_s")):
                q = rs[rs.faz == f]
                if len(q):
                    d[key] = (q.zaman.iloc[0] - bas) * HZ
            if d["t_p"] is not None or d["t_s"] is not None:
                izler.append(d)
    return izler


def izleri_ikinci(bolme: str, ag_listesi=("HL", "GE", "HT")):
    """Second-source traces (veri/ikinci_kaynak, EIDA federator) for ISK picks, same item format as
    izleri_yukle, with d['kaynak'] = network code. Events are assigned to splits by olcek_bolme.csv, so a
    source-B record can never be in a different split than its event (no event leakage by construction)."""
    from obspy import read as _read
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    evler = set(bol[bol.bolme == bolme].evid)
    meta = pd.read_csv(SONUC / "isk_digeri_istasyon.csv")
    meta = meta[(meta.kaynak == "federator") & meta.Network.isin(ag_listesi)].drop_duplicates("Station")
    ag = meta.set_index("Station").Network.to_dict()
    ref = pd.read_csv(SONUC / "olcek_referans.csv")
    ref = ref[(ref.ajans == "ISK") & ref.istasyon.isin(ag) & ref.evid.isin(evler)]
    ref = ref.assign(zaman=ref.zaman.map(UTCDateTime))
    izler = []
    for (evid, sta), rs in ref.groupby(["evid", "istasyon"]):
        f = od.VERI / "ikinci_kaynak" / f"{evid}_{ag[sta]}.{sta}.mseed"
        if not f.exists() or f.stat().st_size == 0:
            continue
        try:
            s = _read(str(f))
            s.merge(method=1, fill_value=0)
            s.resample(HZ)
            bas, son = max(t.stats.starttime for t in s), min(t.stats.endtime for t in s)
            s.trim(bas, son)
            b = {t.stats.channel[-1]: t.data.astype(np.float32) for t in s}
            z, n, e = b.get("Z"), b.get("N", b.get("1")), b.get("E", b.get("2"))
            if z is None or n is None or e is None:
                continue
            L = min(len(z), len(n), len(e))
            x = np.stack([z[:L], n[:L], e[:L]])
        except Exception:
            continue
        d = {"evid": evid, "sta": sta, "x": x, "bas": bas, "ref": rs, "t_p": None, "t_s": None,
             "kaynak": ag[sta]}
        for fz, key in (("P", "t_p"), ("S", "t_s")):
            q = rs[rs.faz == fz]
            if len(q):
                d[key] = (q.zaman.iloc[0] - bas) * HZ
        if d["t_p"] is not None or d["t_s"] is not None:
            izler.append(d)
    return izler


def _iz_olustur(f, evid, sta, rs, kaynak):
    """One trace item from a cached MiniSEED file and the reference rows `rs` of that station."""
    from obspy import read as _read
    if not f.exists() or f.stat().st_size == 0:
        return None
    try:
        s = _read(str(f))
        s.merge(method=1, fill_value=0)
        s.resample(HZ)
        bas, son = max(t.stats.starttime for t in s), min(t.stats.endtime for t in s)
        s.trim(bas, son)
        b = {t.stats.channel[-1]: t.data.astype(np.float32) for t in s}
        z, n, e = b.get("Z"), b.get("N", b.get("1")), b.get("E", b.get("2"))
        if z is None or n is None or e is None:
            return None
        L = min(len(z), len(n), len(e))
        x = np.stack([z[:L], n[:L], e[:L]])
    except Exception:
        return None
    d = {"evid": evid, "sta": sta, "x": x, "bas": bas, "ref": rs, "t_p": None, "t_s": None, "kaynak": kaynak}
    for fz, key in (("P", "t_p"), ("S", "t_s")):
        q = rs[rs.faz == fz]
        if len(q):
            d[key] = (q.zaman.iloc[0] - bas) * HZ
    return d if (d["t_p"] is not None or d["t_s"] is not None) else None


def izleri_ek(etiket: str, bolme: str):
    """Additional KOERI set (veri_olcekle_ek.py), own folder veri/koeri_ek_<etiket>/. bolme: train|val|test,
    where test = the final_test events fixed by hash before any download. Same-code-different-station check as
    in the main set (distance from the catalog origin vs the ISC distance)."""
    from obspy.geodetics import gps2dist_azimuth
    kat = pd.read_csv(SONUC / f"ek_{etiket}_katalog.csv").set_index("evid")
    hedef = {"train": "train", "val": "val", "test": "final_test"}[bolme]
    evler = set(kat[kat.bolme == hedef].index)
    ref = pd.concat([pd.read_csv(f) for f in SONUC.glob(f"ek_{etiket}*_referans.csv")], ignore_index=True)
    ref = ref.drop_duplicates(["evid", "istasyon", "faz"])
    ref = ref[ref.evid.isin(evler)].assign(zaman=lambda d: d.zaman.map(UTCDateTime))
    ko = od.ko_istasyonlari()
    izler = []
    for (evid, sta), rs in ref.groupby(["evid", "istasyon"]):
        if sta not in ko.index:
            continue
        km = gps2dist_azimuth(kat.loc[evid, "enlem"], kat.loc[evid, "boylam"],
                              ko.loc[sta, "Latitude"], ko.loc[sta, "Longitude"])[0] / 1000
        if abs(km - rs.uzaklik_km.iloc[0]) > 5:
            continue
        d = _iz_olustur(od.VERI / f"koeri_ek_{etiket}" / "mseed" / f"{evid}_{sta}.mseed", evid, sta, rs,
                        f"koeri_ek_{etiket}")
        if d is not None:
            izler.append(d)
    return izler


def izleri_tu(bolme: str):
    """AFAD broadband network TU via the EIDA federator (veri/tu_agi), AFAD reference picks of the main events."""
    bol = pd.read_csv(SONUC / "olcek_bolme.csv")
    evler = set(bol[bol.bolme == bolme].evid)
    ref = pd.read_csv(SONUC / "olcek_referans.csv")
    from tu_agi_pilot import TU
    ref = ref[ref.istasyon.isin(TU) & ref.evid.isin(evler)].assign(zaman=lambda d: d.zaman.map(UTCDateTime))
    izler = []
    for (evid, sta), rs in ref.groupby(["evid", "istasyon"]):
        d = _iz_olustur(od.VERI / "tu_agi" / f"{evid}_TU.{sta}.mseed", evid, sta, rs, "TU")
        if d is not None:
            izler.append(d)
    return izler


def kaynak_yukle(ad: str, bolme: str):
    return izleri_tu(bolme) if ad == "tu" else izleri_ek(ad, bolme)


def gurultu_yukle(en_fazla: int) -> list[dict]:
    """Pre-event noise records (veri/gurultu, from veri_gurultu.py) as noise-only training items."""
    from obspy import read as _read
    out = []
    for f in sorted((od.VERI / "gurultu").glob("*.mseed")):
        if f.stat().st_size == 0 or len(out) >= en_fazla:
            continue
        try:
            s = _read(str(f))
            s.merge(method=1, fill_value=0)
            s.resample(HZ)
            bas, son = max(t.stats.starttime for t in s), min(t.stats.endtime for t in s)
            s.trim(bas, son)
            b = {t.stats.channel[-1]: t.data.astype(np.float32) for t in s}
            z, n, e = b.get("Z"), b.get("N", b.get("1")), b.get("E", b.get("2"))
            if z is None or n is None or e is None:
                continue
            L = min(len(z), len(n), len(e))
            if L > PENCERE:
                out.append({"gurultu": True, "x": np.stack([z[:L], n[:L], e[:L]]), "t_p": None, "t_s": None,
                            "dosya": f})
        except Exception:
            continue
    return out


def norm(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (np.abs(x).max() + 1e-8)


AUG = 0  # round 2: 1 = stronger augmentation (polarity flip, extra noise, horizontal channel dropout), set by --aug


def guclu_aug(x, rng):
    x = x.copy()
    if rng.random() < 0.5:
        x = -x
    if rng.random() < 0.5:  # extra white noise at a random level
        x = x + rng.normal(0, 1, x.shape) * x.std() * rng.uniform(0.05, 0.4)
    if rng.random() < 0.15:  # drop one horizontal component
        x[rng.integers(1, 3)] = 0
    return x.astype(np.float32)


KOD = None  # round 3: decoding parameters (dict) or None
DAMIT_RASTGELE = 0.0  # round 3: share of windows at a uniformly random position of the record (not centred on a labelled phase)
KODA = 0.0  # probability of a "late coda" negative window (no picks), set by --koda


def pencere(d, rng):
    n = d["x"].shape[1]
    if d.get("gurultu"):  # pure noise record: random window, no labels
        bas = int(rng.integers(0, n - PENCERE + 1))
        hedef = torch.stack([torch.ones(PENCERE), torch.zeros(PENCERE), torch.zeros(PENCERE)])
        return torch.from_numpy(norm(d["x"][:, bas:bas + PENCERE])), hedef, float("nan"), float("nan")
    son = max(t for t in (d["t_p"], d["t_s"]) if t is not None)
    lo = max(int(son) + 500, 0)
    if KODA > 0 and rng.random() < KODA and n - PENCERE >= lo:
        # hard negative: window starting 5 s after the last labelled phase (coda, no P/S onset)
        bas = int(rng.integers(lo, n - PENCERE + 1))
        x = d["x"][:, bas:bas + PENCERE]
        hedef = torch.stack([torch.ones(PENCERE), torch.zeros(PENCERE), torch.zeros(PENCERE)])
        return torch.from_numpy(norm(x)), hedef, float("nan"), float("nan")
    if n <= PENCERE:
        bas = 0
    elif DAMIT_RASTGELE > 0 and rng.random() < DAMIT_RASTGELE:
        bas = int(rng.integers(0, n - PENCERE + 1))
    else:
        pk = [t for t in (d["t_p"], d["t_s"]) if t is not None]
        ref = rng.choice(pk)
        lo = int(max(0, ref - PENCERE + 200))
        hi = int(min(n - PENCERE, ref - 200))
        bas = int(rng.integers(lo, hi + 1)) if hi >= lo else int(max(0, min(n - PENCERE, ref - PENCERE // 2)))
    x = d["x"][:, bas:bas + PENCERE]
    if x.shape[1] < PENCERE:
        x = np.pad(x, ((0, 0), (0, PENCERE - x.shape[1])))
    if AUG:
        x = guclu_aug(x, rng)
    t = []
    for k in ("t_p", "t_s"):
        v = d[k]
        t.append(v - bas if v is not None and 0 <= v - bas < PENCERE else None)
    p = gauss_etiket(PENCERE, t[0])
    s = gauss_etiket(PENCERE, t[1])
    hedef = torch.stack([(1 - p - s).clamp(0, 1), p, s])
    return (torch.from_numpy(norm(x)), hedef,
            float("nan") if t[0] is None else t[0] / HZ, float("nan") if t[1] is None else t[1] / HZ)


def parti(izler, idx, rng):
    xs, hs, tp, ts = zip(*[pencere(izler[i], rng) for i in idx])
    return torch.stack(xs), torch.stack(hs), torch.tensor(tp), torch.tensor(ts)


def cihaz_sec(ad: str) -> torch.device:
    """'cpu' (default everywhere), 'cuda' (error if unavailable) or 'auto' (cuda when available)."""
    if ad == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if ad == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return torch.device(ad)


def kaydet_devam(yol: Path, model, opt, epok: int, en_iyi: float, bekle: int, gecmis: list, rng) -> None:
    """Per-epoch resume state (written atomically): model, optimizer, counters, history and both RNG states."""
    durum = {"model": model.state_dict(), "opt": opt.state_dict(), "epok": epok, "en_iyi": en_iyi, "bekle": bekle,
             "gecmis": gecmis, "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}
    gecici = yol.with_suffix(".tmp")
    torch.save(durum, gecici)
    os.replace(gecici, yol)


def yukle_devam(yol: Path, model, opt, rng, cihaz=None) -> tuple[int, float, int, list]:
    """Restore a resume file; returns (next_epoch, en_iyi, bekle, gecmis)."""
    d = torch.load(yol, weights_only=False, map_location=cihaz or "cpu")
    model.load_state_dict(d["model"])
    opt.load_state_dict(d["opt"])
    rng.bit_generator.state = d["np_rng"]
    torch.set_rng_state(d["torch_rng"].cpu())
    return d["epok"] + 1, d["en_iyi"], d["bekle"], d["gecmis"]


@torch.no_grad()
def cikarim(model, d, esik=0.3):
    """Sliding-window probabilities -> peaks -> DataFrame(istasyon, faz, zaman)."""
    model.eval()
    cihaz = next(model.parameters()).device
    x = d["x"]
    n = x.shape[1]
    adim = PENCERE // 2
    baslar = list(range(0, max(1, n - PENCERE + 1), adim))
    if baslar[-1] + PENCERE < n:
        baslar.append(n - PENCERE)
    top = np.zeros((3, n), dtype=np.float32)
    say = np.zeros(n, dtype=np.float32)
    for b in baslar:
        w = x[:, b:b + PENCERE]
        if w.shape[1] < PENCERE:
            w = np.pad(w, ((0, 0), (0, PENCERE - w.shape[1])))
        p = model(torch.from_numpy(norm(w)).unsqueeze(0).to(cihaz))[0].cpu().numpy()
        e = min(PENCERE, n - b)
        top[:, b:b + e] += p[:, :e]
        say[b:b + e] += 1
    top /= np.maximum(say, 1)
    if KOD is not None:  # round 3 physics-aware decoding: S must follow the strongest P of the SAME record (no catalog origin/location used)
        ip = int(np.argmax(top[1]))
        if top[1][ip] >= KOD["p_esik"]:
            top[2, :ip + int(KOD["marj_s"] * HZ)] *= KOD["gamma"]
            top[2, ip + int(KOD["maks_s"] * HZ):] *= KOD["gamma_son"]
    satirlar = []
    for kanal, faz in ((1, "P"), (2, "S")):
        pk, ozl = find_peaks(top[kanal], height=esik, distance=int(HZ))
        for i, h in zip(pk, ozl["peak_heights"]):
            satirlar.append({"istasyon": d["sta"], "faz": faz, "zaman": d["bas"] + float(i) / HZ,
                             "p": float(h)})
    return pd.DataFrame(satirlar, columns=["istasyon", "faz", "zaman", "p"])


class PhaseNetSarmal(torch.nn.Module):
    """SeisBench PhaseNet (output order P, S, N) -> [Noise, P, S] like FazCRNN."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[:, [2, 0, 1]]


TG = (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def val_f1(model, izler):
    """Checkpoint score: mean of the best (over thresholds TG) pooled F1 for P and S on the validation items."""
    sayi = {t: {"P": [0, 0, 0], "S": [0, 0, 0]} for t in TG}
    for evid in sorted({d["evid"] for d in izler}):
        grup = [d for d in izler if d["evid"] == evid]
        pk = pd.concat([cikarim(model, d, TG[0]) for d in grup], ignore_index=True)
        ref = pd.concat([d["ref"] for d in grup], ignore_index=True)
        for t in TG:
            k, fp = od.eslestir_hizli(ref, pk[pk.p >= t])
            dk = pd.DataFrame(k)
            if dk.empty:
                continue
            for f in ("P", "S"):
                x = dk[dk.faz == f]
                s = sayi[t][f]
                s[0] += int(x.tp.sum()); s[1] += int(fp[f]); s[2] += int(len(x) - x.tp.sum())
    best = {f: max(2 * sayi[t][f][0] / max(2 * sayi[t][f][0] + sayi[t][f][1] + sayi[t][f][2], 1) for t in TG)
            for f in ("P", "S")}
    return (best["P"] + best["S"]) / 2, best


def degerlendir_coklu(model, izler, ad, bolme, esikler):
    """Metrics at several thresholds with ONE inference pass per trace (picks found at the lowest threshold are
    filtered by probability for the higher ones); same numbers as calling degerlendir() per threshold."""
    en_dusuk = min(esikler)
    pks = {}
    for evid in sorted({d["evid"] for d in izler}):
        grup = [d for d in izler if d["evid"] == evid]
        pks[evid] = (pd.concat([cikarim(model, d, en_dusuk) for d in grup], ignore_index=True),
                     pd.concat([d["ref"] for d in grup], ignore_index=True))
    return pd.concat([degerlendir(model, izler, ad, bolme, e, onbellek=pks) for e in esikler])


def degerlendir(model, izler, ad, bolme, esik=0.3, onbellek=None):
    kayit, fp_top = [], {"P": 0, "S": 0}
    for evid in sorted({d["evid"] for d in izler}):
        grup = [d for d in izler if d["evid"] == evid]
        if onbellek is None:
            pk = pd.concat([cikarim(model, d, esik) for d in grup], ignore_index=True)
            ref = pd.concat([d["ref"] for d in grup], ignore_index=True)
        else:
            pk, ref = onbellek[evid]
            pk = pk[pk.p >= esik]
        k, fp = od.eslestir_hizli(ref, pk)
        for x in k:
            x.update(model=ad, evid=evid)
        kayit += k
        for f in fp_top:
            fp_top[f] += fp[f]
    df = pd.DataFrame(kayit)
    satir = []
    for faz in ("P", "S"):
        d = df[df.faz == faz]
        tp = int(d.tp.sum())
        h = d[d.tp].artik_s.astype(float)
        fp = fp_top[faz]
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / len(d) if len(d) else float("nan")
        satir.append({"bolme": bolme, "model": ad, "esik": esik, "faz": faz, "referans": len(d), "TP": tp, "FP": fp,
                      "FN": len(d) - tp, "precision": prec, "recall": rec,
                      "F1": 2 * prec * rec / (prec + rec) if prec and rec else 0.0,
                      "MAE_s": h.abs().mean(), "RMSE_s": math.sqrt((h ** 2).mean()) if len(h) else float("nan"),
                      "ortalama_artik_s": h.mean()})
    return pd.DataFrame(satir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epok", type=int, default=20)
    ap.add_argument("--parti", type=int, default=32)
    ap.add_argument("--tekrar", type=int, default=3, help="windows per trace per epoch")
    ap.add_argument("--ad", default="crnn_v1")
    ap.add_argument("--max-iz", type=int, default=0, help="debug: limit traces")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--pos-agirlik", type=float, default=1.0, help="BCE weight near phases")
    ap.add_argument("--model", default="crnn", choices=["crnn", "phasenet-stead", "phasenet-instance"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--koda", type=float, default=0.0, help="share of late-coda negative windows")
    ap.add_argument("--gurultu", type=int, default=0, help="number of pre-event noise records to add to training")
    ap.add_argument("--secim", default="loss", choices=["loss", "f1"], help="checkpoint rule: val loss or val F1")
    ap.add_argument("--val-her", type=int, default=1, help="evaluate val F1 every N epochs (slow models)")
    ap.add_argument("--val-adim", type=int, default=1, help="use every k-th validation item for the F1 score")
    ap.add_argument("--kaynaklar", default="", help="comma list of extra sources to add to training: y2010,m40,tu")
    ap.add_argument("--kaynak-eval", default="y2010,m40,tu", help="sources evaluated on their val/test records")
    ap.add_argument("--ikinci", default="none", choices=["none", "train", "eval"],
                    help="second source (federator): train = add to training and val loss; eval = only evaluate on it")
    ap.add_argument("--sabir", type=int, default=6, help="early stopping patience (epochs)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"], help="default cpu = unchanged")
    ap.add_argument("--w-s", type=float, default=1.5, help="weight of the S BCE term (round 2)")
    ap.add_argument("--aug", type=int, default=0, help="1 = stronger augmentation (round 2)")
    ap.add_argument("--dondur", type=int, default=0, help="PhaseNet: freeze the input layers and first N down blocks")
    ap.add_argument("--val-yarim", default="", help="round 2: use only validation events of half V1 or V2 for checkpoint selection")
    ap.add_argument("--ogretmen", default="", help="round 3: teacher name for tur2_modeller.kur (distillation)")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the hard label in the distillation target")
    ap.add_argument("--damit-rastgele", type=float, default=0.0, help="share of random-position windows")
    ap.add_argument("--stead-npz", default="", help="round 3: npz of the remotely read STEAD subset (src/stead_parca.py)")
    ap.add_argument("--stead-n", type=int, default=20000, help="number of STEAD traces used")
    ap.add_argument("--sadece-stead", action="store_true", help="stage 1 of pretraining: train on STEAD only")
    ap.add_argument("--baslangic", default="", help="start from this checkpoint (modeller/<name>.pt) = stage 2 fine-tuning")
    ap.add_argument("--devam", action="store_true", help="resume from modeller/<ad>_devam.pt when it exists")
    a = ap.parse_args()
    cihaz = cihaz_sec(a.device)

    global KODA, AUG, DAMIT_RASTGELE
    KODA = a.koda
    AUG = a.aug
    DAMIT_RASTGELE = a.damit_rastgele
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    # CPU training uses all cores; with --device cuda the heavy math is on the GPU, and many CPU threads in several
    # processes only thrash (measured: load 28 on 12 threads, GPU at 4%), so 2 threads are enough there
    torch.set_num_threads(2 if cihaz.type == "cuda" else max(1, os.cpu_count() or 1))
    egitim = izleri_yukle("train")
    val = izleri_yukle("val")
    test = izleri_yukle("test")
    if a.max_iz:
        egitim, val, test = egitim[:a.max_iz], val[:a.max_iz], test[:a.max_iz]
    val_l = val
    ik_val = ik_test = []
    if a.ikinci != "none":
        ik_val, ik_test = izleri_ikinci("val"), izleri_ikinci("test")
        if a.ikinci == "train":
            ik_tr = izleri_ikinci("train")
            egitim = egitim + ik_tr
            val_l = val + ik_val
            print(f"second source added: train {len(ik_tr)}, val {len(ik_val)}", flush=True)
    ekler = {}  # source -> (val, test) items, evaluated separately
    for s in [x for x in a.kaynak_eval.split(",") if x]:
        ekler[s] = (kaynak_yukle(s, "val"), kaynak_yukle(s, "test"))
    for s in [x for x in a.kaynaklar.split(",") if x]:
        tr = kaynak_yukle(s, "train")
        egitim = egitim + tr
        val_l = val_l + ekler[s][0] if s in ekler else val_l + kaynak_yukle(s, "val")
        print(f"source {s} added to training: train {len(tr)}, val {len(ekler[s][0]) if s in ekler else '?'}", flush=True)
    if a.stead_npz:
        z = np.load(a.stead_npz)
        zx, ztp, zts = z["x"], z["tp"], z["ts"]  # load each array ONCE (NpzFile re-reads on every access)
        gecerli = np.flatnonzero(np.isfinite(zx.reshape(len(zx), -1)).all(1))  # float16 overflow made some traces inf/NaN: drop them
        n_s = min(a.stead_n, len(gecerli))
        ix = np.random.default_rng(0).choice(gecerli, n_s, replace=False)
        st = [{"x": np.nan_to_num(zx[i][[2, 1, 0]].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), "t_p": float(ztp[i]), "t_s": float(zts[i]), "evid": f"stead{i}",
               "sta": "ST", "bas": 0.0, "ref": None} for i in ix]  # STEAD channel order is E,N,Z -> Z,N,E
        egitim = st if a.sadece_stead else egitim + st
        print(f"STEAD subset: {len(st)} traces ({'only' if a.sadece_stead else 'added'})", flush=True)
    if a.val_yarim:
        import hashlib
        yar = lambda e: "V1" if int(hashlib.md5(e.encode()).hexdigest(), 16) % 2 == 0 else "V2"
        val_l = [d for d in val_l if yar(d["evid"]) == a.val_yarim]
        print("checkpoint selection on validation half", a.val_yarim, "traces:", len(val_l), flush=True)
    if a.gurultu:
        egitim = egitim + gurultu_yukle(a.gurultu)
    print(f"traces: train {len(egitim)}, val {len(val)}, test {len(test)}, "
          f"second source val {len(ik_val)} test {len(ik_test)}; extra sources "
          f"{ {k: (len(v[0]), len(v[1])) for k, v in ekler.items()} }", flush=True)

    if a.model in ("phasenet-stead", "phasenet-instance"):
        import seisbench.models as sbm
        model = PhaseNetSarmal(sbm.PhaseNet.from_pretrained(a.model.split("-")[1]))
        if a.dondur:
            for n_, p_ in model.net.named_parameters():
                if n_.startswith(("inc", "in_bn")) or any(n_.startswith(f"down_branch.{i}.") for i in range(a.dondur)):
                    p_.requires_grad = False
    else:
        model = FazCRNN()
    kayip_fn = BilesikKayip(lam=a.lam, pos_agirlik=a.pos_agirlik, w_s=a.w_s)
    if a.baslangic:
        model.load_state_dict(torch.load(MODEL_DIR / f"{a.baslangic}.pt", map_location="cpu"))
        print("initialised from", a.baslangic, flush=True)
    model.to(cihaz)
    ogretmen = None
    if a.ogretmen:
        import tur2_modeller as tm
        ogretmen = tm.kur(a.ogretmen).to(cihaz).eval()
        for p_ in ogretmen.parameters():
            p_.requires_grad = False
        print("teacher:", a.ogretmen, "alpha", a.alpha, flush=True)
    opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr)
    bekle = 0
    MODEL_DIR.mkdir(exist_ok=True)
    en_iyi, gecmis = float("inf"), []
    devam_yol = MODEL_DIR / f"{a.ad}_devam.pt"
    baslangic = 0
    if a.devam and devam_yol.exists():
        baslangic, en_iyi, bekle, gecmis = yukle_devam(devam_yol, model, opt, rng, cihaz)
        print(f"resumed from {devam_yol.name}: next epoch {baslangic}", flush=True)
    for epok in range(baslangic, a.epok):
        model.train()
        t0 = time.time()
        sira = np.concatenate([rng.permutation(len(egitim)) for _ in range(a.tekrar)])
        toplam, nb = 0.0, 0
        for i in range(0, len(sira), a.parti):
            x, h, tp, ts = (t.to(cihaz) for t in parti(egitim, sira[i:i + a.parti], rng))
            if len(x) < 2:
                continue
            if ogretmen is not None:
                with torch.no_grad():
                    h = a.alpha * h + (1 - a.alpha) * ogretmen(x).clamp(0, 1)
            kayip = kayip_fn(model(x), h, tp, ts, epok=epok)
            opt.zero_grad()
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            toplam += kayip.item(); nb += 1
        model.eval()
        with torch.no_grad():
            vr = np.random.default_rng(0)
            vk = []
            for i in range(0, len(val_l), 64):
                x, h, tp, ts = (t.to(cihaz) for t in parti(val_l, list(range(i, min(i + 64, len(val_l)))), vr))
                # always evaluate with the full loss (time term on) so epochs are comparable
                vk.append(kayip_fn(model(x), h, tp, ts, epok=10**6).item())
        v = float(np.mean(vk)) if vk else float("nan")
        extra = ""
        if a.secim == "f1" and epok % a.val_her != 0 and epok != a.epok - 1:
            gecmis.append({"epok": epok, "train_kayip": toplam / max(nb, 1), "val_kayip": v})
            print(f"epoch {epok}: train {toplam / max(nb, 1):.4f} val-loss {v:.4f} (F1 not evaluated) "
                  f"({time.time() - t0:.0f} s)", flush=True)
            kaydet_devam(devam_yol, model, opt, epok, en_iyi, bekle, gecmis, rng)
            continue
        if a.secim == "f1":  # checkpoint chosen by validation F1 (mean of best P and S F1), lower v = better
            skor, bst = val_f1(model, val_l[::a.val_adim])
            extra = f" valF1 P {bst['P']:.3f} S {bst['S']:.3f}"
            gecmis.append({"epok": epok, "train_kayip": toplam / max(nb, 1), "val_kayip": v, "val_f1_P": bst["P"],
                           "val_f1_S": bst["S"]})
            v = 1.0 - skor
        else:
            gecmis.append({"epok": epok, "train_kayip": toplam / max(nb, 1), "val_kayip": v})
        print(f"epoch {epok}: train {toplam / max(nb, 1):.4f} val {v:.4f}{extra} ({time.time() - t0:.0f} s)", flush=True)
        if epok >= kayip_fn.isinma_epok and not (v >= en_iyi):
            en_iyi, bekle = v, 0
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODEL_DIR / f"{a.ad}.pt")
        elif epok >= kayip_fn.isinma_epok:
            bekle += 1
            if bekle >= a.sabir:
                print("early stopping", flush=True)
                break
        elif epok == kayip_fn.isinma_epok - 1:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODEL_DIR / f"{a.ad}.pt")  # fallback checkpoint
        kaydet_devam(devam_yol, model, opt, epok, en_iyi, bekle, gecmis, rng)
    if not (MODEL_DIR / f"{a.ad}.pt").exists():
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODEL_DIR / f"{a.ad}.pt")  # run shorter than warm-up
    if gecmis:  # --epok 0 = evaluate an existing checkpoint only
        pd.DataFrame(gecmis).to_csv(SONUC / f"{a.ad}_egitim_gecmisi.csv", index=False)

    model.load_state_dict(torch.load(MODEL_DIR / f"{a.ad}.pt", map_location=cihaz))
    sonuc = pd.concat([degerlendir_coklu(model, izler, a.ad, b, (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7))
                       for b, izler in ([("val", val), ("test", test), ("val_B", ik_val), ("test_B", ik_test)]
                                        + [(f"{p}_{s}", v[0] if p == "val" else v[1])
                                           for s, v in ekler.items() for p in ("val", "test")])
                       if len(izler)])
    sonuc.to_csv(SONUC / f"{a.ad}_metrikler.csv", index=False)
    print(sonuc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
