"""Headless test of the Streamlit analyst panel against a running API (no browser needed).

Prerequisite: the API runs on FAZ_API (default http://127.0.0.1:8765) with a temporary DB, e.g.
  env FAZ_MODEL=crnn-v3 FAZ_DB=/tmp/faz_test.db FAZ_ARSIV=/tmp/faz_arsiv \
      uvicorn servis.api:app  --port 8765
Steps: POST a cached KOERI record to /pick, load servis/panel.py with streamlit.testing, check there is
no exception and the queue is shown, press "Onayla", check the pick moved to the confirmed counter.

Usage: python src/panel_apptest.py
"""
import os
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

KOK = Path(__file__).resolve().parents[1]
API = os.environ.setdefault("FAZ_API", "http://127.0.0.1:8765")


def metrikler(at):
    return {m.label: m.value for m in at.metric}


def main() -> None:
    kayit = KOK / "veri" / "mseed" / "us6000py6h_AKDM.mseed"
    r = httpx.post(f"{API}/pick", files={"dosya": ("a.mseed", kayit.read_bytes())}, timeout=120)
    print("POST /pick:", r.status_code, [(o["faz"], o["olasilik"], o["durum"]) for o in r.json()["okumalar"]])
    at = AppTest.from_file(str(KOK / "servis" / "panel.py"), default_timeout=60).run()
    print("exceptions:", [e.value for e in at.exception])
    print("metrics before:", metrikler(at))
    print("queue radio options:", at.radio[0].options if at.radio else "none")
    onayla = [b for b in at.button if b.label == "Onayla"]
    onayla[0].click().run()
    print("exceptions after click:", [e.value for e in at.exception])
    print("metrics after Onayla:", metrikler(at))


if __name__ == "__main__":
    main()
