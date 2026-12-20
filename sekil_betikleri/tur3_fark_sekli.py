"""Round 3 figures: paired F1 differences on the new test t3c (sonuclar/t3_farklar.csv). Usage: python sekil_uret.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

K = Path(__file__).parent
SON = K.parent / "sonuclar"
YESIL, KIRMIZI, GRI = "#009E73", "#D55E00", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
AD = {"PhaseNet-stead": "PhaseNet stead", "EQTransformer-instance": "EQT instance", "EQTransformer-stead": "EQT stead", "R2:CRNN-S3": "S ağırlıklı CRNN"}
GR = {"R3:CRNN-D": "Damıtılmış CRNN", "R3:Topluluk-E": "Topluluk"}


def tr(x, d=3):
    return f"{abs(x):.{d}f}".replace(".", ",")


def ciz(ax, d, faz, sat, fs, ms, lw, yazi):
    for i, (a, b) in enumerate(sat):
        r = d[(d.A == a) & (d.B == b) & (d.faz == faz)].iloc[0]
        anl = r.p_holm < 0.05 and (r.ci_lo > 0 or r.ci_hi < 0)  # significant only after the Holm correction
        renk = (YESIL if r.dF1 > 0 else KIRMIZI) if anl else GRI
        ax.errorbar(r.dF1, i, xerr=[[r.dF1 - r.ci_lo], [r.ci_hi - r.dF1]], fmt="o", color=renk, ms=ms, lw=lw, capsize=5)
        ax.text(max(r.ci_hi, 0) + 0.008, i, ("+" if r.dF1 > 0 else "−") + tr(r.dF1), ha="left", va="center", fontsize=yazi, color=renk, fontweight="bold")
    ax.axvline(0, color="black", lw=1.6)
    ax.set_yticks(range(len(sat)))
    ax.set_yticklabels([f"{GR.get(a, a)} − {AD.get(b, b)}" for a, b in sat], fontsize=fs)
    ax.set_ylim(len(sat) - 0.5, -0.5)
    ax.set_xlim(-0.12, 0.17)
    ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))


d = pd.read_csv(SON / "t3_farklar.csv")
tam = [(a, b) for a in GR for b in AD]
fig, eks = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
for ax, faz in zip(eks, ("S", "P")):
    ciz(ax, d, faz, tam, 13, 9, 3, 12)
    ax.set_title(f"{faz} fazı" + (" (ana ölçüt)" if faz == "S" else ""), loc="left", fontsize=16)
    ax.set_xlabel("F1 farkı (çizgi: %95 aralık)", fontsize=13)
fig.subplots_adjust(left=0.33, right=0.99, top=0.93, bottom=0.12, wspace=0.05)
fig.savefig(K.parent / "sekiller" / "u3_fark_tam.png", dpi=150, facecolor="white")
sl = [("R3:CRNN-D", "PhaseNet-stead"), ("R3:CRNN-D", "EQTransformer-instance"), ("R3:Topluluk-E", "PhaseNet-stead"), ("R3:Topluluk-E", "EQTransformer-instance")]
fig, ax = plt.subplots(figsize=(12, 3.7))
ciz(ax, d, "S", sl, 18, 14, 4, 22)
ax.set_xlabel("S fazı, F1 farkı (çizgi: %95 aralık)", fontsize=20)
ax.tick_params(axis="x", labelsize=18)
fig.subplots_adjust(left=0.47, right=0.99, top=0.97, bottom=0.2)
fig.savefig(K.parent / "sekiller" / "u3_fark_slayt.png", dpi=150, facecolor="white")
print("ok")
