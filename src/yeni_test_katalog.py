"""Round 2: catalog of the NEW pristine test set 't35' (ISC catalog, Turkey, magnitude 3.5-3.99, 2010-2026; the existing catalogs hold only M>=4.5 before 2020, so 2010-2019 small events are new).
Leakage rules (fixed before any download/training):
  1. drop any event within 120 s and 100 km of an event in ANY existing catalog (same earthquake under another id);
  2. drop any event within 24 h and 30 km of a TRAIN or VAL event of the existing catalogs - removes aftershocks and
     foreshocks of sequences the models were trained or tuned on (a 3 d / 50 km rule would remove 99 % of all
     candidates because the existing catalogs already cover most Turkish sequences);
  3. only ISC events whose location name contains 'Turkey'.
All remaining events are final_test (never used for training or tuning). Output: sonuclar/ek_t35_katalog.csv
Usage: python src/yeni_test_katalog.py
"""
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SON = Path(__file__).resolve().parents[1] / "sonuclar"
URL = ("https://www.isc.ac.uk/fdsnws/event/1/query?starttime={a}&endtime={b}&minmagnitude=3.5&maxmagnitude=3.99"
       "&minlatitude=35.5&maxlatitude=42.5&minlongitude=25.5&maxlongitude=45.0&format=text&orderby=time-asc")


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def main():
    parcalar = []
    for y in range(2010, 2027):
        for a, b in ((f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y + 1}-01-01")):
            txt = urllib.request.urlopen(URL.format(a=a + "T00:00:00", b=b + "T00:00:00"), timeout=180).read().decode()
            parcalar.append(pd.read_csv(io.StringIO(txt), sep="|"))
    k = pd.concat(parcalar, ignore_index=True)
    k = k[k.EventType == "earthquake"]
    print("ISC events M3.5-3.99 in box:", len(k))
    k = k[k.EventLocationName.fillna("").str.contains("Turkey")]
    print("with 'Turkey' in location name:", len(k))
    k = pd.DataFrame({"evid": "isc" + k["#EventID"].astype(str), "zaman": k.Time.astype(str) + "Z", "enlem": k.Latitude,
                      "boylam": k.Longitude, "derinlik_km": k["Depth/km"], "M": k.Magnitude, "yer": k.EventLocationName})
    mevcut = []
    for f in SON.glob("ek_*_katalog.csv"):
        d = pd.read_csv(f)
        if "t35" in f.name:
            continue
        mevcut.append(d[["evid", "zaman", "enlem", "boylam", "bolme"]])
    ana = pd.read_csv(SON / "olcek_bolme.csv")
    mevcut.append(ana[["evid", "zaman", "enlem", "boylam", "bolme"]])
    m = pd.concat(mevcut, ignore_index=True)
    m["t"] = pd.to_datetime(m.zaman, utc=True).astype("int64") / 1e9
    k["t"] = pd.to_datetime(k.zaman, utc=True).astype("int64") / 1e9
    print("existing events compared:", len(m))
    dup, art = [], []
    for r in k.itertuples():
        yakin = m[(m.t - r.t).abs() < 86400]
        d = haversine(r.enlem, r.boylam, yakin.enlem.values, yakin.boylam.values) if len(yakin) else np.array([])
        dt = (yakin.t.values - r.t)
        dup.append(bool(((np.abs(dt) < 120) & (d < 100)).any()))
        egitim = yakin.bolme.isin(["train", "val"]).values if len(yakin) else np.array([], bool)
        art.append(bool(((d < 30) & egitim).any()))
    k["kopya"], k["artci_yakin"] = dup, art
    print("same earthquake as existing event:", sum(dup), "| within 24 h / 30 km of a train/val event:", sum(art))
    k = k[~(k.kopya | k.artci_yakin)].drop(columns=["t", "kopya", "artci_yakin"]).drop_duplicates("evid")
    import hashlib
    k["bolme"], k["kaynak"] = "final_test", "koeri_ek_t35"
    # processing order = fixed pseudo-random order (md5 of the id), so stopping early never biases the sample
    k["_h"] = k.evid.map(lambda e: hashlib.md5(e.encode()).hexdigest())
    k = k.sort_values("_h").drop(columns="_h")
    k.to_csv(SON / "ek_t35_katalog.csv", index=False)
    print("new pristine test catalog:", len(k), "events", k.zaman.min(), k.zaman.max())


if __name__ == "__main__":
    main()
