"""Round 3 (c): a REMOTELY READ subset of STEAD (HTTP range requests; the 91 GB file is never downloaded).
Reads N random buckets (1024 traces each), keeps local earthquake traces with P and S arrival labels, outside the Turkey box
(lat 35.5-42.5, lon 25.5-45.0) so no event of our test sets can be in it, stores float16 in veri/stead_parca/parca.npz.
Usage: .venv-gpu/bin/python src/stead_parca.py [N_BUCKETS]"""
import sys, time
from pathlib import Path
import fsspec, h5py, numpy as np, pandas as pd, seisbench

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
KOK = Path(__file__).resolve().parents[1]
t0 = time.time()
m = pd.read_csv(seisbench.remote_root + "datasets/stead/metadata.csv")
m = m[(m.trace_category == "earthquake_local") & m.trace_p_arrival_sample.notna() & m.trace_s_arrival_sample.notna()]
tr = (m.source_latitude_deg.between(35.5, 42.5)) & (m.source_longitude_deg.between(25.5, 45.0))
print("quake traces with P and S:", len(m), "inside Turkey box (dropped):", int(tr.sum()), flush=True)
m = m[~tr]
b = m.trace_name.str.extract(r"bucket(\d+)\$(\d+),")
m = m.assign(bucket=b[0].astype(int), idx=b[1].astype(int))
rng = np.random.default_rng(0)
secili = rng.choice(sorted(m.bucket.unique()), size=N, replace=False)
f = fsspec.filesystem("http").open(seisbench.remote_root + "datasets/stead/waveforms.hdf5", "rb", block_size=4 * 1024 * 1024, cache_type="readahead")
h = h5py.File(f, "r")
X, TP, TS, SNR, KAY = [], [], [], [], []
for k, bk in enumerate(secili):
    a = h["data"][f"bucket{bk}"][()]
    q = m[m.bucket == bk]
    X.append(a[q.idx.values].astype(np.float16)); TP += list(q.trace_p_arrival_sample.astype(int)); TS += list(q.trace_s_arrival_sample.astype(int))
    SNR += list(q.trace_snr_db.astype(str)); KAY += [int(bk)] * len(q)
    print("bucket", bk, len(q), round(time.time() - t0), "s", flush=True)
X = np.concatenate(X)
np.savez(KOK / "veri" / "stead_parca" / "parca.npz", x=X, tp=np.array(TP), ts=np.array(TS), bucket=np.array(KAY))
print("saved", X.shape, round(X.nbytes / 1e9, 2), "GB", round(time.time() - t0), "s")
