"""Diagnose a trained CRNN: distribution of peak probabilities on val traces (does it under-confident?).

Usage: python src/crnn_diagnose.py crnn_v2
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egitim_crnn as eg  # noqa: E402
from crnn_model import FazCRNN, PENCERE  # noqa: E402


def main(ad: str) -> None:
    model = FazCRNN()
    model.load_state_dict(torch.load(eg.MODEL_DIR / f"{ad}.pt"))
    model.eval()
    val = eg.izleri_yukle("val")[:150]
    rng = np.random.default_rng(0)
    mp, ms = [], []
    with torch.no_grad():
        for d in val:
            x, h, tp, ts = eg.pencere(d, rng)
            p = model(x.unsqueeze(0))[0]
            if not np.isnan(tp):
                mp.append(float(p[1].max()))
            if not np.isnan(ts):
                ms.append(float(p[2].max()))
    for ad_, v in (("P", mp), ("S", ms)):
        v = np.array(v)
        print(ad_, "n", len(v), "max-prob quantiles 10/50/90:", np.quantile(v, [0.1, 0.5, 0.9]).round(3),
              "share>0.3:", (v > 0.3).mean().round(3), "share>0.1:", (v > 0.1).mean().round(3))


if __name__ == "__main__":
    main(sys.argv[1])
