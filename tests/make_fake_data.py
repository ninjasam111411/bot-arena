"""Fake prices for offline testing only (real runs download real data)."""
import json, numpy as np, pandas as pd
from pathlib import Path
root = Path(__file__).resolve().parent.parent
cfg = json.loads((root/"config.json").read_text())
rng = np.random.default_rng(0)
idx = pd.bdate_range("2016-01-01", "2026-12-04")
cols = cfg["universe"]
drift = rng.normal(0.0003, 0.0004, len(cols)); vol = rng.uniform(0.01, 0.045, len(cols))
r = rng.normal(drift, vol, (len(idx), len(cols)))
px = 100*np.exp(np.cumsum(r, axis=0))
(root/"data").mkdir(exist_ok=True)
pd.DataFrame(px, index=idx, columns=cols).to_csv(root/"data"/"prices.csv")
print("fake data", px.shape)
