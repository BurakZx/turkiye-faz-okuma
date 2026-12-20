"""Round 3 screening on validation: counts for NAME or NAME@gamma,gamma_son (physics-aware decoding on top of the model).
Usage: gpu-lock .venv-gpu/bin/python src/tur3_tara.py NAME[@g,gs] ..."""
import pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tur2_ortak as o, tur2_modeller as m

iz = pickle.load(open("/tmp/val_izler.pkl", "rb")) if Path("/tmp/val_izler.pkl").exists() else o.val_izler()
for arg in sys.argv[1:]:
    ad, _, k = arg.partition("@")
    kod = None
    if k:
        g, gs = [float(x) for x in k.split(",")]
        kod = {"gamma": g, "gamma_son": gs, "marj_s": 0.5, "maks_s": 90.0, "p_esik": 0.3}
    t = time.time()
    o.sayimla(ad, m.kur(ad), iz, kod=kod)
    print("done", arg, round(time.time() - t), "s", flush=True)
