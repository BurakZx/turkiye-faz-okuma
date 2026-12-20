import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import on_deneme as od  # noqa: E402


def rastgele(seed):
    rng = np.random.default_rng(seed)
    st = ["A", "B", "C", "D"]
    ref = pd.DataFrame([{"istasyon": rng.choice(st), "faz": rng.choice(["P", "S"]), "zaman": float(rng.uniform(0, 100)),
                         "uzaklik_km": float(rng.uniform(5, 150))} for _ in range(int(rng.integers(1, 30)))])
    tah = pd.DataFrame([{"istasyon": rng.choice(st + ["Z"]), "faz": rng.choice(["P", "S"]),
                         "zaman": float(rng.uniform(0, 100)), "p": float(rng.uniform(0.05, 1))}
                        for _ in range(int(rng.integers(0, 60)))], columns=["istasyon", "faz", "zaman", "p"])
    return ref, tah


def test_hizli_equals_original_on_random_data():
    for seed in range(60):
        ref, tah = rastgele(seed)
        for esik in (0.0, 0.5):
            t = tah[tah.p >= esik]
            k1, fp1 = od.eslestir(ref, t)
            k2, fp2 = od.eslestir_hizli(ref, t)
            assert fp1 == fp2
            assert len(k1) == len(k2)
            for a, b in zip(k1, k2):
                assert a["istasyon"] == b["istasyon"] and a["faz"] == b["faz"] and a["tp"] == b["tp"]
                assert (a["artik_s"] is None) == (b["artik_s"] is None)
                if a["artik_s"] is not None:
                    assert abs(a["artik_s"] - b["artik_s"]) < 1e-12
