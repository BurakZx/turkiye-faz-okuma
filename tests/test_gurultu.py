import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import egitim_crnn as eg  # noqa: E402


def test_noise_item_gives_empty_labels():
    d = {"gurultu": True, "x": np.random.default_rng(0).normal(size=(3, 9000)).astype("float32"),
         "t_p": None, "t_s": None}
    x, h, tp, ts = eg.pencere(d, np.random.default_rng(1))
    assert x.shape == (3, eg.PENCERE) and h.shape == (3, eg.PENCERE)
    assert float(h[0].min()) == 1.0 and float(h[1].max()) == 0.0 and float(h[2].max()) == 0.0
    assert np.isnan(float(tp)) and np.isnan(float(ts))


def test_coda_negative_has_no_label_and_late_start():
    eg.KODA = 1.0
    try:
        d = {"x": np.random.default_rng(0).normal(size=(3, 9500)).astype("float32"), "t_p": 2000.0, "t_s": 2800.0}
        x, h, tp, ts = eg.pencere(d, np.random.default_rng(2))
        assert float(h[1].max()) == 0.0 and np.isnan(float(tp))
    finally:
        eg.KODA = 0.0
