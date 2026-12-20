"""Analyst panel (Streamlit AppTest) against the in-process API: Onayla, Reddet and Duzelt paths.

httpx.get/post are redirected to a FastAPI TestClient, so no server and no browser are needed."""
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from servis.api import uygulama_olustur  # noqa: E402
from test_servis import SahteOkuyucu, mseed  # noqa: E402

PANEL = Path(__file__).resolve().parents[1] / "servis" / "panel.py"


@pytest.fixture
def istemci(tmp_path, monkeypatch):
    c = TestClient(uygulama_olustur(tmp_path / "t.db", SahteOkuyucu(), tmp_path / "arsiv"))
    taban = "http://127.0.0.1:8000"
    monkeypatch.setattr(httpx, "get", lambda url, **kw: c.get(url.replace(taban, ""), params=kw.get("params")))
    monkeypatch.setattr(httpx, "post", lambda url, **kw: c.post(url.replace(taban, ""), json=kw.get("json")))
    r = c.post("/pick", files={"dosya": ("a.mseed", mseed())})
    assert r.status_code == 200
    return c


def durumlar(c):
    return {o["faz"]: o["durum"] for o in c.get("/okumalar").json()}


def dugme(at, etiket):
    return [b for b in at.button if b.label == etiket][0]


def test_panel_loads_with_queue(istemci):
    at = AppTest.from_file(str(PANEL), default_timeout=60).run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Bekleyen"] == "1"  # S (0.45) waits, P (0.92) auto-accepted


def test_onayla(istemci):
    at = AppTest.from_file(str(PANEL), default_timeout=60).run()
    dugme(at, "Onayla").click().run()
    assert not at.exception
    assert durumlar(istemci)["S"] == "onaylandi"


def test_reddet(istemci):
    at = AppTest.from_file(str(PANEL), default_timeout=60).run()
    dugme(at, "Reddet").click().run()
    assert not at.exception
    assert durumlar(istemci)["S"] == "reddedildi"


def test_duzelt_saves_corrected_time_to_training_labels(istemci):
    at = AppTest.from_file(str(PANEL), default_timeout=60).run()
    at.number_input[0].set_value(0.35).run()
    dugme(at, "Düzelt ve kaydet").click().run()
    assert not at.exception
    assert durumlar(istemci)["S"] == "duzeltildi"
    etiket = istemci.get("/egitim-etiketleri").json()
    assert len(etiket) == 1 and etiket[0]["karar"] == "duzelt" and etiket[0]["faz"] == "S"
    assert etiket[0]["zaman"].startswith("2025-04-23T09:49:17.35")  # 17.00 s + 0.35 s correction
