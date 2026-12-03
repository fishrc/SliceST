import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/liangtao/research/me/full_auto")
import datasets as ds_mod

DATASETS = ["MVC", "MBA", "HBC", "ME", "151508", "151509", "151510", "151671", "151672"]
CACHE_ROOT = Path("/home/liangtao/research/me/full_auto/input_cache")
OUT_DIR = Path("/home/liangtao/research/SliceST/sem_cache/prompts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

for ds in DATASETS:
    cfg = ds_mod._config(ds)
    a, ids_raw, y_raw, _ = ds_mod._official_input(ds, cfg)
    with np.load(CACHE_ROOT / ds / "features.npz", allow_pickle=False) as pkt:
        ids_cache = np.asarray(pkt["ids"], dtype=str)
        y_cache = np.asarray(pkt["y"])
    assert np.array_equal(ids_raw, ids_cache), f"{ds}: spot ID mismatch"
    assert np.array_equal(y_raw, y_cache), f"{ds}: label mismatch"

    X = a.X.toarray() if not isinstance(a.X, np.ndarray) else np.asarray(a.X)
    X = X.astype(np.float32, copy=False)
    genes = a.var_names.to_numpy(dtype=str)

    raw_idx = np.argsort(X, axis=1)[:, -10:][:, ::-1]
    raw10 = [", ".join(genes[row]) for row in raw_idx]

    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    Z = (X - mu) / (sd + 1e-6)
    z_top50_idx = np.argsort(Z, axis=1)[:, -50:][:, ::-1]

    z10 = [", ".join(genes[row[:10]]) for row in z_top50_idx]
    payload = {
        "dataset": ds,
        "n_spots": int(a.n_obs),
        "raw10_mean": raw10,
        "zscore10_last": z10,
        "zscore20_last": [", ".join(genes[row[:20]]) for row in z_top50_idx],
        "zscore30_last": [", ".join(genes[row[:30]]) for row in z_top50_idx],
        "zscore50_last": [", ".join(genes[row[:50]]) for row in z_top50_idx],
    }
    tmp = OUT_DIR / f"{ds}.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    tmp.replace(OUT_DIR / f"{ds}.json")
    print(f"[{ds}] n={a.n_obs} raw10[0]=({raw10[0]}) | zscore10[0]=({z10[0]})", flush=True)
