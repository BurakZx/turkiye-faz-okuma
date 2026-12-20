"""Round 2: FREEZE. Writes sonuclar/tur2/final_modeller.json: the 6 ready models and the 6 round-1 models with their
round-1 thresholds, plus the round-2 candidates with thresholds chosen on the WHOLE validation set (V1+V2).
Usage: .venv-gpu/bin/python src/tur2_dondur.py "R2:Name=ref1[,ref2,ref3]" ...   (ref = tur2_modeller.kur name)"""
import json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import final_2026 as fi
import tur2_modeller as tm
import tur2_ortak as o

iz = pickle.load(open("/tmp/val_izler.pkl", "rb")) if Path("/tmp/val_izler.pkl").exists() else o.val_izler()
esik1 = json.loads(fi.ESIK_JSON.read_text())
spec = []
for ad, (grp, kind, ref) in fi.model_listesi().items():
    tur = "sb" if kind == "sb" else "r1"
    spec.append({"name": ad, "group": grp, "tur": tur, "ref": list(ref) if kind == "sb" else ad, "esik": esik1[ad]})
for arg in sys.argv[1:]:
    grup, refs = arg.split("=")
    refs = refs.split(",")
    for i, r in enumerate(refs):
        d = o.sayimla(r, tm.kur(r), iz)
        evs = sorted(d.evid.unique())
        es = {fz: o.en_iyi_esik(d, evs, fz)[0] for fz in ("P", "S")}
        spec.append({"name": grup if len(refs) == 1 else f"{grup}-s{i + 1}", "group": grup, "tur": "x", "ref": r, "esik": es})
        print(grup, r, es, flush=True)
Path(o.SON / "final_modeller.json").write_text(json.dumps(spec, indent=1))
print(len(spec), "models frozen")
