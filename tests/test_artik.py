import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from artik_analizi import ozet  # noqa: E402


def test_ozet_counts_and_recall():
    g = pd.DataFrame({"faz": ["S"] * 4, "tp": [True, True, False, False],
                      "artik_s": [0.2, -0.1, None, None]})
    o = ozet(g, ["faz"]).iloc[0]
    assert o.n == 2 and o.referans == 4 and o.recall == 0.5
    assert abs(o.medyan - 0.05) < 1e-9
