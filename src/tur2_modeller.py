"""Round 2: model wrappers. Every model maps a peak-normalised window (B, 3, 3001) to probabilities (B, 3, 3001) in
the order [noise, P, S], like FazCRNN, so eg.cikarim() works for all of them (also ready models and ensembles)."""
from __future__ import annotations
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
from crnn_model import FazCRNN  # noqa: E402


class Hazir(torch.nn.Module):
    """Ready SeisBench model (PhaseNet or EQTransformer) with its own pre-processing, as a [N, P, S] module."""

    def __init__(self, ad: str, agirlik: str):
        super().__init__()
        import seisbench.models as sbm
        self.ad = ad
        self.m = getattr(sbm, ad).from_pretrained(agirlik)

    def forward(self, x):
        n = x.shape[-1]
        b = self.m.annotate_batch_pre(x.clone(), {})
        if self.ad == "EQTransformer":
            pad = self.m.in_samples - n
            b = torch.nn.functional.pad(b, (0, pad))
            _, p, s = self.m(b)
            p, s = p[:, :n], s[:, :n]
        else:
            o = self.m(b)  # order P, S, N
            p, s = o[:, 0], o[:, 1]
        return torch.stack([(1 - p - s).clamp(0, 1), p, s], dim=1)


class TTA(torch.nn.Module):
    """Test-time augmentation: average of the model output over small time shifts of the input."""

    def __init__(self, m, kaymalar=(0, 50, -50, 100, -100)):
        super().__init__()
        self.m, self.k = m, kaymalar

    def forward(self, x):
        return sum(torch.roll(self.m(torch.roll(x, s, -1)), -s, -1) for s in self.k) / len(self.k)


class Topluluk(torch.nn.Module):
    """Probability-average ensemble of modules (optionally weighted)."""

    def __init__(self, parcalar, agirlik=None):
        super().__init__()
        self.parcalar = torch.nn.ModuleList(parcalar)
        self.w = agirlik or [1.0] * len(parcalar)

    def forward(self, x):
        top = sum(w * m(x) for w, m in zip(self.w, self.parcalar)) / sum(self.w)
        return top


def crnn(ck: str):
    m = FazCRNN()
    m.load_state_dict(torch.load(eg.MODEL_DIR / f"{ck}.pt", map_location="cpu"))
    return m.eval()


def pn(ck: str, taban="stead"):
    import seisbench.models as sbm
    m = eg.PhaseNetSarmal(sbm.PhaseNet.from_pretrained(taban))
    m.load_state_dict(torch.load(eg.MODEL_DIR / f"{ck}.pt", map_location="cpu"))
    return m.eval()


CRNN_M3F = ["crnn_M3f_s42", "crnn_M3f_s1", "crnn_M3f_s2"]
FT_M3F = ["pn_M3f", "pn_M3f_s1", "pn_M3f_s2"]
CRNN_D = ["t3_damit_a0", "t3_damit_a0_s1", "t3_damit_a0_s2"]  # round 3: CRNN distilled from the ensemble (seeds 42, 1, 2)
CRNN_D2 = ["t3_damit_e5", "t3_damit_e5_s1", "t3_damit_e5_s2"]  # round 3: CRNN distilled from the PN-instance-extended ensemble
CRNN_S3 = ["t2_crnn_ws3", "t2_crnn_ws3_s1", "t2_crnn_ws3_s2"]  # round 2: CRNN with S weight 3 (seeds 42, 1, 2)


def kur(ad: str):
    """Build a named candidate (all on CPU; caller moves to device)."""
    if ad.startswith("TTA:"):
        return TTA(kur(ad[4:]))
    if ad.startswith("T3:"):  # round-3 trained checkpoint, T3:name:crnn
        _, ck, tur = ad.split(":")
        return crnn(ck) if tur == "crnn" else pn(ck, tur.split("-")[1])
    if ad == "PN-stead":
        return Hazir("PhaseNet", "stead")
    if ad == "PN-instance":
        return Hazir("PhaseNet", "instance")
    if ad == "EQT-instance":
        return Hazir("EQTransformer", "instance")
    if ad == "CRNN-s42":
        return crnn(CRNN_M3F[0])
    if ad.startswith("CRNN-s") and ad[6:] in ("1", "2"):
        return crnn(f"crnn_M3f_s{ad[6:]}")
    if ad in ("FT-s42", "FT-s1", "FT-s2"):
        return pn({"FT-s42": FT_M3F[0], "FT-s1": FT_M3F[1], "FT-s2": FT_M3F[2]}[ad])
    if ad.startswith("T2:"):  # round-2 trained checkpoint, e.g. T2:t2_pn_inst_lr3_d2:phasenet-instance  /  T2:name:crnn
        _, ck, tur = ad.split(":")
        return crnn(ck) if tur == "crnn" else pn(ck, tur.split("-")[1])
    if ad == "CRNN-3seed":
        return Topluluk([crnn(c) for c in CRNN_M3F])
    if ad == "CRNN3+PN-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_M3F]), Hazir("PhaseNet", "stead")])
    if ad == "CRNN3+EQT-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_M3F]), Hazir("EQTransformer", "instance")])
    if ad == "PN-stead+EQT-instance":
        return Topluluk([Hazir("PhaseNet", "stead"), Hazir("EQTransformer", "instance")])
    if ad == "CRNN3+PN-stead+EQT-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_M3F]), Hazir("PhaseNet", "stead"), Hazir("EQTransformer", "instance")])
    if ad in ("S3-s42", "S3-s1", "S3-s2"):
        return crnn({"S3-s42": CRNN_S3[0], "S3-s1": CRNN_S3[1], "S3-s2": CRNN_S3[2]}[ad])
    if ad == "S3-3seed":
        return Topluluk([crnn(c) for c in CRNN_S3])
    if ad == "S3x3+PN-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3]), Hazir("PhaseNet", "stead")])
    if ad == "S3x3+FT3":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3]), Topluluk([pn(c) for c in FT_M3F])])
    if ad == "S3x3+FT3+PN-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead")])
    if ad == "S3x3+CRNN3+PN-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3 + CRNN_M3F]), Hazir("PhaseNet", "stead")])
    if ad in ("D3-s42", "D3-s1", "D3-s2"):
        return crnn(CRNN_D[("D3-s42", "D3-s1", "D3-s2").index(ad)])
    if ad in ("E5-s42", "E5-s1", "E5-s2"):
        return crnn(CRNN_D2[("E5-s42", "E5-s1", "E5-s2").index(ad)])
    if ad == "E5-3seed":
        return Topluluk([crnn(c) for c in CRNN_D2])
    if ad == "E5x3+S3x3+FT3+PN-stead+PN-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_D2 + CRNN_S3]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead"), Hazir("PhaseNet", "instance")])
    if ad == "D3":
        return Topluluk([crnn(c) for c in CRNN_D])
    if ad == "D3x3+FT3+PN-stead+PN-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_D]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead"), Hazir("PhaseNet", "instance")])
    if ad == "D3+S3x3+FT3+PN-stead+PN-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_D + CRNN_S3]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead"), Hazir("PhaseNet", "instance")])
    if ad == "S3x3+FT3+PN-stead+EQT-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead"), Hazir("EQTransformer", "stead")])
    if ad == "S3x3+FT3+PN-stead+PN-instance":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_S3]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead"), Hazir("PhaseNet", "instance")])
    if ad == "FT3+PN-stead":
        return Topluluk([Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead")])
    if ad == "CRNN3+FT3":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_M3F]), Topluluk([pn(c) for c in FT_M3F])])
    if ad == "CRNN3+FT3+PN-stead":
        return Topluluk([Topluluk([crnn(c) for c in CRNN_M3F]), Topluluk([pn(c) for c in FT_M3F]), Hazir("PhaseNet", "stead")])
    if ad == "FT-3seed":
        return Topluluk([pn(c) for c in FT_M3F])
    raise KeyError(ad)
