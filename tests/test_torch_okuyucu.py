"""TorchOkuyucu: sahte modelle (ağırlık gerekmez) pencereleme, eşik ve zaman dönüşümü."""
import sys
from pathlib import Path

import numpy as np
import torch
from obspy import Stream, Trace, UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from servis.okuyucu import TorchOkuyucu  # noqa: E402

T0 = UTCDateTime("2025-04-23T09:49:00")


class TepeModel(torch.nn.Module):
    """P için örnek 1500'de (pencere içinde 15 s) 0.9 tepe, S için 2000'de 0.4 tepe."""

    def forward(self, x):
        b, _, n = x.shape
        p = torch.zeros(b, 3, n)
        p[:, 1, 1500] = 0.9
        p[:, 2, 2000] = 0.4
        p[:, 0] = 1 - p[:, 1] - p[:, 2]
        return p


def akis(n=3001):
    return Stream([Trace(np.random.default_rng(0).normal(size=n).astype("float32"),
                         header={"network": "KO", "station": "TEST", "channel": f"HH{c}",
                                 "sampling_rate": 100, "starttime": T0}) for c in "ZNE"])


def test_tek_pencere_zaman_ve_olasilik():
    o = TorchOkuyucu(TepeModel(), "sahte", "t", {"P": 0.5, "S": 0.3}).oku(akis())
    p = [x for x in o if x.faz == "P"][0]
    assert abs((p.zaman - (T0 + 15.0))) < 1e-6 and abs(p.olasilik - 0.9) < 1e-6
    assert [x.faz for x in o] == ["P", "S"] and o[0].istasyon == "TEST"


def test_faz_basina_esik():
    o = TorchOkuyucu(TepeModel(), "sahte", "t", {"P": 0.5, "S": 0.6}).oku(akis())
    assert [x.faz for x in o] == ["P"]  # S tepesi 0.4 < 0.6


def test_eksik_bilesen_bos_doner():
    st = akis()
    st.remove(st.select(channel="HHE")[0])
    assert TorchOkuyucu(TepeModel(), "sahte", "t", {"P": 0.5, "S": 0.3}).oku(st) == []
