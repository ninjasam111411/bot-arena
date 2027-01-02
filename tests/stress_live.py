"""Plays ~5 months of daily runs and crash checks in a throwaway copy, on real past prices moved to future
dates, with trouble added: price outages, missing tickers, a stock split, a bad price, a market crash.
Run: python tests/stress_live.py"""
import json
import os
import random
import shutil
import sys
import tempfile
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp()) / "arena"
shutil.copytree(SRC, TMP, ignore=shutil.ignore_patterns(".git", "experiments", "__pycache__"))
os.chdir(TMP)
sys.path.insert(0, str(TMP))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import live  # noqa: E402
import watch  # noqa: E402
from arena import market, notify, trust  # noqa: E402

rng = random.Random(5)
raw = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True).ffill().iloc[-520:]
days = [d for d in pd.bdate_range("2025-01-02", "2027-12-31") if market.is_market_day(d.date())]
end = next(i for i, d in enumerate(days) if d >= pd.Timestamp("2027-06-01"))
raw.index = days[end - len(raw) + 1:end + 1]
state = json.loads(Path("state/arena.json").read_text())
lp, j = state["last_prices"], raw.index.searchsorted(pd.Timestamp("2026-12-31"))
raw = raw[[c for c in raw if c in lp]]
raw = raw * (pd.Series(lp).reindex(raw.columns) / raw.iloc[j])
crash = raw.index.searchsorted(pd.Timestamp("2027-04-06"))
raw.iloc[crash:, [i for i, c in enumerate(raw) if not c.endswith("-USD")]] *= 0.94
SPLIT_DAY, splits = pd.Timestamp("2027-03-02"), set()
now = {"t": None, "out": False, "missing": set(), "bad": None}


def view():
    f = raw[raw.index <= now["t"].normalize().tz_localize(None)].copy()
    today = now["t"].normalize().tz_localize(None)
    for s in splits:  # Yahoo shows history already adjusted for the split
        if today >= SPLIT_DAY:
            f[s] = f[s] / 2
    if today in f.index:
        if now["out"]:
            f.loc[today, [c for c in f if not c.endswith("-USD")]] = np.nan
        f.loc[today, list(now["missing"])] = np.nan
        if now["bad"]:
            f.loc[today, now["bad"]] *= 7.3
    return f


def download(t, period=None, interval="1d", **k):
    one = isinstance(t, str)
    if t == "^VIX":
        return pd.DataFrame({"Close": [18.0]})
    f = view().reindex(columns=[t] if one else list(t))
    if interval != "1d":
        if now["out"]:
            raise RuntimeError("outage")
        if now["bad"] and now["bad"] in f:
            f.iloc[-1, f.columns.get_loc(now["bad"])] /= 7.3
        f = f.iloc[-3:]
        f.index = f.index.tz_localize("America/New_York") + pd.Timedelta(hours=14)
    return {"Close": f[t] if one else f}


class Ticker:
    def __init__(self, s):
        today = now["t"].normalize().tz_localize(None)
        rows = {pd.Timestamp(d, tz="America/New_York"): (0.0, float(raw[s].iloc[-1]) * 0.003) for d in ("2027-03-19",)}
        if s in splits:
            rows[SPLIT_DAY.tz_localize("America/New_York")] = (2.0, 0.0)
        self.actions = pd.DataFrame([{"Stock Splits": a, "Dividends": b} for d, (a, b) in sorted(rows.items())
                                     if d.tz_localize(None) <= today],
                                    index=pd.DatetimeIndex([d for d in sorted(rows) if d.tz_localize(None) <= today]),
                                    columns=["Stock Splits", "Dividends"])
        self.dividends = self.actions["Dividends"]


yf = types.ModuleType("yfinance")
yf.download, yf.Ticker = download, Ticker
sys.modules["yfinance"] = yf
fake_now = lambda: now["t"]
for m in (market, live):
    m.now_et = fake_now
live.is_weekend = lambda: now["t"].day_of_week >= 5
live.time.sleep = lambda s: None
live.collect = lambda *a, **k: None
msgs = []
notify.send = lambda *a, **k: msgs.append(a[0]) or True

seen = {"outages": 0, "sold": 0, "split": 0, "div": 0}
prev = None
for d in pd.date_range("2027-01-04", "2027-05-28"):
    load = lambda: json.loads(Path("state/arena.json").read_text())
    st = load()
    held = sorted({p["symbol"] for b in st["bots"] if b["alive"] for p in b["positions"] if not p["symbol"].endswith("-USD")})
    if d == SPLIT_DAY:
        splits = set(held)
    open_day = market.is_market_day(d.date())
    now.update(out=open_day and rng.random() < 0.08, missing=set(rng.sample(held, 1)) if held and rng.random() < 0.06 else set(),
               bad=rng.choice(held) if held and rng.random() < 0.05 else None)
    if open_day and not now["out"] and not now["bad"]:
        now["t"] = pd.Timestamp(f"{d.date()} 10:30", tz="America/New_York")
        watch.main()
    now["t"] = pd.Timestamp(f"{d.date()} 14:45", tz="America/New_York")
    live.main()
    if now["out"]:
        seen["outages"] += 1
        assert load()["needs_rerun"]
        assert not [e for e in load()["events"] if e.startswith(str(d.date())) and ("bought" in e or " sold " in e) and "-USD" not in e]
        now.update(out=False, t=pd.Timestamp(f"{d.date()} 18:00", tz="America/New_York"))
        live.main()
    st = load()
    assert st["last_run"] == str(d.date()) and not st["needs_rerun"]
    for b in st["bots"]:
        ds = [h[0] for h in b["history"]]
        assert len(ds) == len(set(ds)), f"{b['id']} has a day twice"
    tot = trust._money_now(st)
    if prev:
        assert abs(tot / prev - 1) < 0.15, f"{d.date()}: total jumped {prev:.2f} -> {tot:.2f}"
    prev = tot
ev = load()["events"]
fired, born = sum("deleted" in e for e in ev), sum(" born (" in e for e in ev)
print(f"OK: total ${tot:.2f}, outages {seen['outages']}, fired {fired}, born {born}, "
      f"splits {sum('split' in e for e in ev)}, dividends {sum('dividend' in e for e in ev)}, trades {sum('bought' in e or ' sold ' in e for e in ev)}, "
      f"alive {sum(b['alive'] for b in st['bots'])}, plan {st['plan']['history'][-1]}")
assert fired >= 4 and born >= 4 and any("split 2-for-1" in e for e in ev)
