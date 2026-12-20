import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kapsam_ve_bolme import bolge, olay_bolme  # noqa: E402


def test_bolge_labels():
    assert bolge(37.2, 37.0).startswith("East Anatolia")
    assert bolge(40.8, 29.0) == "Marmara"
    assert bolge(39.2, 28.2) == "Aegean/West Anatolia"


def test_split_is_time_ordered_and_covers_all():
    kat = pd.DataFrame({"evid": [f"e{i}" for i in range(20)],
                        "zaman": pd.date_range("2020-01-01", periods=20, freq="30D").astype(str)[::-1]})
    s = olay_bolme(kat)
    assert len(s) == 20 and set(s) == {"train", "val", "test"}
    z = kat.set_index("evid").zaman
    assert z[s[s == "train"].index].max() < z[s[s == "test"].index].min()


def test_split_no_event_in_two_splits():
    kat = pd.DataFrame({"evid": ["a", "b", "c", "d"], "zaman": ["2020", "2021", "2022", "2023"]})
    assert s_unique(olay_bolme(kat))


def s_unique(s):
    return s.index.is_unique
