"""AI forecasts for the bots, from two ready-made models:

- Chronos-Bolt (Amazon): fast general forecaster -> where the price is likely to be in 5 days
- Kronos-mini (open source, trained on candlesticks from 45+ exchanges) -> its own 5-day forecast
  from the full open/high/low/close/volume picture

Each is used for what it's best at: Chronos for a quick, stable price path; Kronos for the
candlestick patterns. Both forecasts are saved in data/forecasts.csv, and the "forecaster"
bots trade on the blend.

    python forecast.py               # today's forecasts for the core assets
    python forecast.py --backfill    # weekly forecasts since 2022 (one-time, ~30-60 min)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "forecasts.csv"
HORIZON = 5
CONTEXT = 256


def load_ohlcv(tickers, start):
    import yfinance as yf
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            df = df[df.index.day_of_week < 5]
            df.columns = ["open", "high", "low", "close", "volume"]
            if len(df) > 60:
                out[t] = df
        except Exception:
            pass
    return out


class ChronosModel:
    name = "chronos"

    def __init__(self):
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        self.pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu",
                                                        torch_dtype=torch.float32)

    def forecast(self, series_list):
        ctx = [self.torch.tensor(s[-CONTEXT:].astype("float32")) for s in series_list]
        q, _ = self.pipe.predict_quantiles(inputs=ctx, prediction_length=HORIZON, quantile_levels=[0.1, 0.5, 0.9])
        q = q.numpy()
        last = np.array([s[-1] for s in series_list])
        med = q[:, -1, 1] / last - 1
        spread = (q[:, -1, 2] - q[:, -1, 0]) / last
        return med, spread


class KronosModel:
    name = "kronos"

    def __init__(self):
        kdir = Path("/tmp/kronos")
        if not kdir.exists():
            import subprocess
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shiyu-coder/Kronos", str(kdir)], check=True)
        sys.path.insert(0, str(kdir))
        from model import Kronos, KronosPredictor, KronosTokenizer
        tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
        mdl = Kronos.from_pretrained("NeoQuasar/Kronos-mini")
        self.pred = KronosPredictor(mdl, tok, device="cpu", max_context=CONTEXT)

    def forecast(self, frames):
        dfs, xs, ys = [], [], []
        for df in frames:
            d = df.iloc[-CONTEXT:]
            dfs.append(d.reset_index(drop=True))
            xs.append(pd.Series(d.index))
            ys.append(pd.Series(pd.bdate_range(d.index[-1] + pd.Timedelta(days=1), periods=HORIZON)))
        outs = self.pred.predict_batch(df_list=dfs, x_timestamp_list=xs, y_timestamp_list=ys, pred_len=HORIZON,
                                       T=1.0, top_p=0.9, sample_count=1, verbose=False)
        last = np.array([d["close"].iloc[-1] for d in dfs])
        fc = np.array([o["close"].iloc[-1] for o in outs])
        return fc / last - 1


def run_for_dates(data, dates, models, log=print):
    rows = []
    for k, d in enumerate(dates):
        frames, names = [], []
        for t, df in data.items():
            sub = df[df.index <= d]
            if len(sub) >= 80 and sub.index[-1] >= d - pd.Timedelta(days=5):
                frames.append(sub)
                names.append(t)
        if not frames:
            continue
        res = {t: {"date": str(d.date()), "ticker": t} for t in names}
        for m in models:
            try:
                if m.name == "chronos":
                    med, spread = m.forecast([f["close"].to_numpy() for f in frames])
                    for t, a, b in zip(names, med, spread):
                        res[t]["chronos"] = round(float(a), 5)
                        res[t]["chronos_spread"] = round(float(b), 5)
                else:  # Kronos needs the same history length for every asset in a batch
                    keep = [(t, f) for t, f in zip(names, frames) if len(f) >= CONTEXT]
                    if keep:
                        ret = m.forecast([f for _, f in keep])
                        for (t, _), a in zip(keep, ret):
                            res[t]["kronos"] = round(float(a), 5)
            except Exception as e:
                log(f"{m.name} failed on {d.date()}: {e}")
        rows += list(res.values())
        if k % 10 == 0:
            log(f"  {d.date()}: {len(names)} assets")
    return rows


def save(rows):
    new = pd.DataFrame(rows)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old, new]).drop_duplicates(["date", "ticker"], keep="last")
    new.sort_values(["date", "ticker"]).to_csv(OUT, index=False)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--since", default="2022-01-01")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    tickers = list(cfg["universe"])  # the core list: forecasts are slow, so not all ~550 assets
    t0 = time.time()
    data = load_ohlcv(tickers, "2020-06-01" if args.backfill else "2025-01-01")
    print(f"Loaded {len(data)} assets in {time.time() - t0:.0f}s")
    models = []
    for M in (ChronosModel, KronosModel):
        try:
            models.append(M())
            print(f"{M.name} ready")
        except Exception as e:
            print(f"{M.name} unavailable: {e}")
    if not models:
        print("No models could load - nothing to do.")
        return
    any_df = next(iter(data.values()))
    if args.backfill:
        idx = any_df.index[any_df.index >= args.since]
        dates = list(idx[idx.day_of_week == 4])  # every Friday
    else:
        dates = [any_df.index[-1]]
    print(f"Forecasting {len(dates)} date(s) with {[m.name for m in models]}")
    rows = run_for_dates(data, dates, models)
    df = save(rows)
    print(f"Saved {len(rows)} forecasts ({len(df)} total) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
