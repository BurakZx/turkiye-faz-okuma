"""Round 3: catalogs of the NEW pristine test set 't3' and of the NEW training pool 'p3' (ISC catalog, Turkey, M 3.5-3.99, 2010-2026, location name WITHOUT 'Turkey' (Aegean, Greece, Cyprus, Black Sea and other neighbouring regions inside the box); third attempt of round 3: M 3.0-3.49 events and the remaining Turkey-named M 4.0-4.49 events have too few picks).
Written and committed BEFORE any download of training data or any training.
Universe U: ISC earthquakes with 'Turkey' in the location name, magnitude 3.0-3.99, minus events that are the same earthquake
(120 s, 100 km) as an event of any existing catalog (incl. t35).
  t3 (pristine test) = the first 900 (fixed md5 order) events of U with M 3.0-3.49 that are NOT within 24 h and 30 km of a TRAIN or VAL
      event of the existing catalogs (same leakage rule as round 2). All t3 events are final_test, never used for training or tuning.
  p3 (training pool) = events of U that are NOT t3 and NOT within 24 h and 30 km of ANY test event: t3, t35, 2026 test, and the test
      partitions of the main set, y2010, m40, y2000.
Both lists are in a fixed pseudo-random order (md5 of the id) so that stopping early never biases the sample.
Output: sonuclar/ek_t3c_katalog.csv, sonuclar/ek_p3c_katalog.csv, sonuclar/ek_t3c_filtre_ozeti.csv
Usage: python src/t3_katalog.py"""
import hashlib, io, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

SON = Path(__file__).resolve().parents[1] / "sonuclar"
URL = ("https://www.isc.ac.uk/fdsnws/event/1/query?starttime={a}&endtime={b}&minmagnitude=3.5&maxmagnitude=3.99"
       "&minlatitude=35.5&maxlatitude=42.5&minlongitude=25.5&maxlongitude=45.0&format=text&orderby=time-asc")


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def yakin(k, m, gun, km):
    """boolean per row of k: some event of m within gun days and km."""
    out = []
    for r in k.itertuples():
        y = m[(m.t - r.t).abs() < gun * 86400]
        out.append(bool((hav(r.enlem, r.boylam, y.enlem.values, y.boylam.values) < km).any()) if len(y) else False)
    return np.array(out)


def main():
    parc = []
    for y in range(2010, 2027):
        for a, b in ((f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y + 1}-01-01")):
            import time
            for deneme in range(12):  # polite: ISC answers 429 when asked too fast
                try:
                    txt = urllib.request.urlopen(URL.format(a=a + "T00:00:00", b=b + "T00:00:00"), timeout=180).read().decode()
                    break
                except urllib.error.HTTPError as e:
                    print("HTTP", e.code, "waiting", flush=True)
                    time.sleep(90)
            time.sleep(3)
            parc.append(pd.read_csv(io.StringIO(txt), sep="|"))
    k = pd.concat(parc, ignore_index=True)
    k = k[(k.EventType == "earthquake") & ~k.EventLocationName.fillna("").str.contains("Turkey")]
    n0 = len(k)
    k = pd.DataFrame({"evid": "isc" + k["#EventID"].astype(str), "zaman": k.Time.astype(str) + "Z", "enlem": k.Latitude, "boylam": k.Longitude,
                      "derinlik_km": k["Depth/km"], "M": k.Magnitude, "yer": k.EventLocationName}).drop_duplicates("evid")
    mev = []
    for f in SON.glob("ek_*_katalog.csv"):
        if f.name in ("ek_t3c_katalog.csv", "ek_p3c_katalog.csv"):
            continue
        d = pd.read_csv(f)
        d["tur"] = "test" if (f.name in ("ek_t35_katalog.csv", "ek_y2026_katalog.csv") or True) else ""
        mev.append(d[["evid", "zaman", "enlem", "boylam", "bolme"]])
    ana = pd.read_csv(SON / "olcek_bolme.csv")[["evid", "zaman", "enlem", "boylam", "bolme"]]
    mev.append(ana)
    m = pd.concat(mev, ignore_index=True)
    m["t"] = pd.to_datetime(m.zaman, utc=True).astype("int64") / 1e9
    k["t"] = pd.to_datetime(k.zaman, utc=True).astype("int64") / 1e9
    # test partitions: t35 (all), y2026 (all, used up), and final_test/test partitions of the others
    test_m = m[m.bolme.isin(["final_test", "test"])]
    test_m = pd.concat([test_m, m[m.evid.isin(pd.read_csv(SON / "ek_y2026_katalog.csv").evid)], m[m.evid.isin(pd.read_csv(SON / "ek_t35_katalog.csv").evid)]]).drop_duplicates("evid")
    egit_m = m[m.bolme.isin(["train", "val"])]
    kopya = yakin(k, m.assign(), 120 / 86400, 100) if False else None
    dup = []
    for r in k.itertuples():
        y = m[(m.t - r.t).abs() < 120]
        dup.append(bool((hav(r.enlem, r.boylam, y.enlem.values, y.boylam.values) < 100).any()) if len(y) else False)
    k["dup"] = dup
    k = k[~k.dup].drop(columns="dup")
    k = k[(k.M >= 3.5) & (k.M < 4.0)]
    n1 = len(k)
    art_egit = yakin(k, egit_m, 1, 30)
    k["_h"] = k.evid.map(lambda e: hashlib.md5(e.encode()).hexdigest())
    k = k.sort_values("_h")
    art_egit = pd.Series(yakin(k, egit_m, 1, 30), index=k.index)
    t3 = k[~art_egit].head(700).copy()  # first 700 in the fixed md5 order (cap); downloaded in this order
    k["near_test"] = False
    # training pool: not t3, not near any test event (incl. t3 itself)
    test_all = pd.concat([test_m[["evid", "zaman", "enlem", "boylam", "t"]], t3[["evid", "zaman", "enlem", "boylam", "t"]]])
    rest = k[~k.evid.isin(t3.evid)].copy()
    rest["yakin_test"] = yakin(rest, test_all, 1, 30)
    p3 = rest[~rest.yakin_test].copy()
    for d, ad, bol in ((t3, "t3c", "final_test"), (p3, "p3c", "train")):
        d = d.drop(columns=[c for c in ("t", "_h", "near_test", "yakin_test") if c in d.columns]).assign(bolme=bol, kaynak=f"koeri_ek_{ad}")
        d.to_csv(SON / f"ek_{ad}_katalog.csv", index=False)
    ozet = pd.DataFrame({"ad": ["isc_toplam_M3_399_turkey_adli", "aynı_deprem_mevcut_katalogda_cikarildi_sonrasi", "t3_olay", "p3_olay", "t3_ile_t3c_ayri_kume"],
                         "deger": [n0, n1, len(t3), len(p3), int(not set(t3.evid) & set(p3.evid))]})
    ozet.to_csv(SON / "ek_t3c_filtre_ozeti.csv", index=False)
    print(ozet.to_string(index=False)); print("t3 M range", t3.M.min(), t3.M.max(), "p3 M", p3.M.min(), p3.M.max())


if __name__ == "__main__":
    main()
