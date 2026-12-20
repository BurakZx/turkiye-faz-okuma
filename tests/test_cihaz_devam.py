"""Device option and per-epoch resume of egitim_crnn.py (tiny model, no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import egitim_crnn as eg  # noqa: E402


def test_cihaz_sec_default_cpu_and_auto():
    assert eg.cihaz_sec("cpu").type == "cpu"
    assert eg.cihaz_sec("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")


def test_cuda_without_gpu_raises():
    if torch.cuda.is_available():
        pytest.skip("GPU present")
    with pytest.raises(RuntimeError):
        eg.cihaz_sec("cuda")


def test_resume_restores_model_optimizer_and_rng(tmp_path):
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    rng = np.random.default_rng(5)
    m(torch.ones(1, 3)).sum().backward()
    opt.step()
    yol = tmp_path / "devam.pt"
    eg.kaydet_devam(yol, m, opt, 4, 0.31, 2, [{"epok": 4}], rng)
    sonraki_np = rng.random(3)
    sonraki_torch = torch.rand(3)
    # fresh objects, then resume
    m2 = torch.nn.Linear(3, 2)
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-2)
    rng2 = np.random.default_rng(99)
    ep, en_iyi, bekle, gecmis = eg.yukle_devam(yol, m2, opt2, rng2)
    assert (ep, en_iyi, bekle, gecmis) == (5, 0.31, 2, [{"epok": 4}])
    for p, q in zip(m.parameters(), m2.parameters()):
        assert torch.equal(p, q)
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    assert np.allclose(rng2.random(3), sonraki_np)
    assert torch.allclose(torch.rand(3), sonraki_torch)
    assert not (tmp_path / "devam.tmp").exists()  # atomic write left no temp file


def test_cikarim_runs_on_model_device():
    class Sahte(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            p = torch.zeros(x.shape[0], 3, x.shape[-1], device=x.device) + self.w * 0
            p[:, 1, 1500] = 0.9
            return p

    d = {"x": np.random.default_rng(0).normal(size=(3, 3001)).astype("float32"), "sta": "T", "bas": 0.0}
    pk = eg.cikarim(Sahte(), d, 0.5)
    assert list(pk.faz) == ["P"] and abs(pk.zaman.iloc[0] - 15.0) < 1e-6
