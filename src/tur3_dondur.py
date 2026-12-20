"""Round 3 FREEZE: sonuclar/tur3/final_modeller.json = round-2 spec (ready, round-1, round-2 models with their frozen thresholds)
+ round-3 candidates with thresholds chosen on the WHOLE validation set. Usage: .venv-gpu/bin/python src/tur3_dondur.py "R3:Name=ref1[,ref2,ref3]" ..."""
import json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tur2_modeller as tm, tur2_ortak as o

iz = pickle.load(open("/tmp/val_izler.pkl", "rb")) if Path("/tmp/val_izler.pkl").exists() else o.val_izler()
spec = json.loads((o.SON / "final_modeller.json").read_text())
for arg in sys.argv[1:]:
    grup, refs = arg.split("=")
    refs = refs.split(",")
    for i, r in enumerate(refs):
        d = o.sayimla(r, tm.kur(r), iz)
        evs = sorted(d.evid.unique())
        es = {fz: o.en_iyi_esik(d, evs, fz)[0] for fz in ("P", "S")}
        spec.append({"name": grup if len(refs) == 1 else f"{grup}-s{i + 1}", "group": grup, "tur": "x", "ref": r, "esik": es})
        print(grup, r, es, flush=True)
(o.SON.parent / "tur3").mkdir(exist_ok=True)
Path(o.SON.parent / "tur3" / "final_modeller.json").write_text(json.dumps(spec, indent=1))
print(len(spec), "models frozen")
