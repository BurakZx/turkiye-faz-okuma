"""Faz başına kalibre otomatik kabul eşiği (okuyucu.kabul) API'de uygulanır."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from servis.api import uygulama_olustur  # noqa: E402
from test_servis import SahteOkuyucu, mseed  # noqa: E402


def istemci(tmp_path, kabul):
    o = SahteOkuyucu()  # P p=0.92, S p=0.45
    o.kabul = kabul
    return TestClient(uygulama_olustur(tmp_path / "t.db", o, tmp_path / "arsiv"))


def durumlar(c):
    r = c.post("/pick", files={"dosya": ("a.mseed", mseed())})
    return {o["faz"]: o["durum"] for o in r.json()["okumalar"]}


def test_faz_basina_esik(tmp_path):
    assert durumlar(istemci(tmp_path, {"P": 0.95, "S": 0.40})) == {"P": "bekliyor", "S": "otomatik_kabul"}


def test_none_esik_hic_kabul_etmez(tmp_path):
    assert durumlar(istemci(tmp_path, {"P": None, "S": None})) == {"P": "bekliyor", "S": "bekliyor"}
