"""HTTP smoke test: POST a cached KOERI record to /pick with a trained model, review one pick, read the
training-label pool. Uses an in-process TestClient and a temporary DB/archive (no files in servis/ change).

Usage: FAZ_MODEL=crnn-v3 python src/servis_http_dene.py   (or ft-w5)
"""
import os
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from servis.api import _okuyucu_sec, uygulama_olustur  # noqa: E402


def main() -> None:
    ad = os.environ.get("FAZ_MODEL", "crnn-v3")
    os.environ["FAZ_MODEL"] = ad
    kayit = KOK / "veri" / "mseed" / "us6000py6h_AKDM.mseed"
    with tempfile.TemporaryDirectory() as tmp:
        app = uygulama_olustur(Path(tmp) / "t.db", _okuyucu_sec(), Path(tmp) / "arsiv")
        c = TestClient(app)
        print("saglik:", c.get("/saglik").json())
        r = c.post("/pick", files={"dosya": ("a.mseed", kayit.read_bytes())})
        print("POST /pick:", r.status_code, r.json())
        bekleyen = c.get("/okumalar", params={"durum": "bekliyor"}).json()
        print("queue (lowest probability first):", [(o["faz"], round(o["olasilik"], 2)) for o in bekleyen])
        if bekleyen:
            oid = bekleyen[-1]["okuma_id"]
            print("review:", c.post(f"/okumalar/{oid}/inceleme", json={"analist": "test", "karar": "onayla"}).json())
        print("training labels:", c.get("/egitim-etiketleri").json())


if __name__ == "__main__":
    main()
