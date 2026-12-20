import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import egitim_crnn as eg  # noqa: E402


class Model(torch.nn.Module):
    """Several P/S peaks of different heights so thresholds change the picks."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        p = torch.zeros(x.shape[0], 3, x.shape[-1]) + self.w * 0
        for pos, h in ((300, 0.9), (800, 0.25), (1500, 0.6), (2200, 0.1)):
            p[:, 1, pos] = h
        for pos, h in ((1000, 0.4), (1100, 0.8), (2600, 0.07)):
            p[:, 2, pos] = h
        return p


def items():
    rng = np.random.default_rng(0)
    out = []
    for e in range(3):
        ref = pd.DataFrame([{"istasyon": "T", "faz": "P", "zaman": 3.0, "uzaklik_km": 50.0},
                            {"istasyon": "T", "faz": "S", "zaman": 10.9, "uzaklik_km": 50.0}])
        out.append({"evid": f"e{e}", "sta": "T", "bas": 0.0, "ref": ref,
                    "x": rng.normal(size=(3, 6000)).astype("float32")})
    return out


def test_one_pass_equals_per_threshold():
    m, it = Model(), items()
    esikler = (0.05, 0.15, 0.3, 0.7)
    a = eg.degerlendir_coklu(m, it, "m", "val", esikler).reset_index(drop=True)
    b = pd.concat([eg.degerlendir(m, it, "m", "val", e) for e in esikler]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
