"""FAZ_MODEL=crnn-final / ft-final: frozen final models are served with validation-chosen thresholds and no auto-accept."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from servis import api  # noqa: E402

KOK = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (KOK / "modeller" / "crnn_M3f_s42.pt").exists(), reason="final checkpoint not present")
@pytest.mark.parametrize("ad,anahtar", [("crnn-final", "CRNN-M3f-s42"), ("ft-final", "FT-M3f-s42")])
def test_final_reader_thresholds_and_no_auto_accept(monkeypatch, ad, anahtar):
    monkeypatch.setenv("FAZ_MODEL", ad)
    o = api._okuyucu_sec()
    esik = json.loads((KOK / "sonuclar" / "final_esikler.json").read_text())[anahtar]
    assert o.esik_faz == esik
    assert o.kabul == {"P": None, "S": None}  # nothing is auto-accepted
