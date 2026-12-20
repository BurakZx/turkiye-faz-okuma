import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import final_2026 as fe  # noqa: E402


def test_model_list_has_six_untrained_and_three_seeds_each():
    m = fe.model_listesi()
    assert len(m) == 12
    assert {v[0] for v in m.values()} >= {"FT-M3f", "CRNN-M3f", "PhaseNet-stead", "EQTransformer-instance"}
    assert sum(1 for v in m.values() if v[0] == "CRNN-M3f") == 3


def test_second_final_evaluation_is_refused(tmp_path, monkeypatch):
    kilit = tmp_path / "KILIT"
    kilit.write_text("done")
    monkeypatch.setattr(fe, "KILIT", kilit)
    with pytest.raises(SystemExit):
        fe.degerlendir()


def test_f1_formula():
    g = pd.DataFrame({"TP": [8, 2], "FP": [1, 1], "FN": [2, 0]})
    assert abs(fe.f1(g) - 2 * 10 / (2 * 10 + 2 + 2)) < 1e-12
