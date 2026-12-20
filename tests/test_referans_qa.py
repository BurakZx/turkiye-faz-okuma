import sys
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from referans_qa_otomatik import kontrol  # noqa: E402

T0 = UTCDateTime("2025-01-01T00:00:00")


def akis(burst_at: float | None):
    rng = np.random.default_rng(1)
    out = []
    for c in "ZNE":
        x = rng.normal(0, 1, 6000)  # 60 s at 100 Hz
        if burst_at is not None:
            i = int(burst_at * 100)
            x[i:i + 800] += rng.normal(0, 15, 800)
        out.append(Trace(x.astype("float32"), header={"network": "KO", "station": "T", "channel": f"HH{c}",
                                                      "sampling_rate": 100, "starttime": T0}))
    return Stream(out)


def test_onset_detected_at_pick():
    r = kontrol(akis(30.0), "P", T0 + 30.0)
    assert r is not None and r[0] > 3.0 and 0 <= r[1] <= 1.0


def test_no_onset_when_noise_only():
    r = kontrol(akis(None), "P", T0 + 30.0)
    assert r is not None and r[0] < 3.0
