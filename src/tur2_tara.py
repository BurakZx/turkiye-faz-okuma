"""Compute validation counts for named candidates. Usage: gpu-lock .venv-gpu/bin/python src/tur2_tara.py NAME [NAME ...]"""
import pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tur2_ortak as o, tur2_modeller as m

iz = pickle.load(open("/tmp/val_izler.pkl", "rb")) if Path("/tmp/val_izler.pkl").exists() else o.val_izler()
for ad in sys.argv[1:]:
    t = time.time()
    o.sayimla(ad, m.kur(ad), iz)
    print("done", ad, round(time.time() - t), "s", flush=True)
