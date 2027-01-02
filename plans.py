"""Morning message (about 7:30am ET): what each bot plans to do today.

Uses yesterday's closing prices, so plans can change if prices move a lot
before the 3:07pm run.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arena import notify
from arena.engine import Bot, decide, score_frame
from arena.news import news_signal
from arena.sim import market_weather

ROOT = Path(__file__).resolve().parent
PLAIN = {"momentum": "rising-fastest", "mean_reversion": "dip-buying", "trend": "uptrend",
         "breakout": "new-high", "hold": "strong long-term", "quality_momentum": "steady-climber",
         "forecaster": "AI-forecast", "council": "team-vote"}


def bot_plan(b: Bot, scores, latest, cfg, news_z, market_ok) -> str:
    g, name = b.genome, b.id.replace("bot-", "")
    acts = decide(copy.deepcopy(b), scores, latest, cfg, news_z, market_ok)
    sells = {a[1] for a in acts if a[0] == "sell"}
    buys = [a for a in acts if a[0] == "buy"]
    stormy = g.get("weather") == "on" and market_ok is False
    parts = []
    for p in b.positions:
        px = latest.get(p["symbol"], p["entry_price"])
        chg = px / p["entry_price"] - 1
        stop = p["entry_price"] * (1 - min(g["stop_loss"], cfg.get("max_stop_loss", 0.25)))
        if p["symbol"] in sells:
            why = ("market weather turned stormy" if stormy else
                   "safety stop hit" if chg <= -min(g["stop_loss"], cfg.get("max_stop_loss", 0.25)) else
                   "profit target reached" if chg >= g["take_profit"] else "its signal faded")
            parts.append(f"SELL {p['symbol']} ({chg:+.1%}, {why})")
        else:
            parts.append(f"keep {p['symbol']} ({chg:+.1%}, sells below ${stop:,.2f})")
    for a in buys:
        parts.append(f"BUY ${a[2]:.2f} of {a[1]}")
    if not parts:
        parts.append("stay in cash - " + ("market weather is stormy" if stormy else
                     f"nothing passes its {PLAIN.get(g['strategy'], '')} test yet"))
    slots = g.get("slots", 1)
    return f"{name} ({len(b.positions)}/{slots} slots): " + "; ".join(parts)


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    from arena import universe as _uni
    cfg = _uni.resolve(cfg)
    sp = ROOT / "state" / "arena.json"
    if not sp.exists():
        return
    state = json.loads(sp.read_text())
    import yfinance as yf
    hist = yf.download(cfg["universe"], period="400d", auto_adjust=True, progress=False)["Close"]
    hist = hist.reindex(columns=cfg["universe"]).dropna(axis=1, how="all")
    hist = hist[hist.index.day_of_week < 5].ffill(limit=3)
    latest = {k: float(v) for k, v in hist.iloc[-1].items() if not np.isnan(v)}
    market_ok = bool(market_weather(hist)[-1])
    nz = news_signal(hist.index).iloc[-1]
    news_z = None if pd.isna(nz) else float(nz)

    bots = [Bot.from_dict(b) for b in state["bots"] if b.get("alive")]
    lines = []
    for b in bots:
        scores = {k: float(v) for k, v in score_frame(hist, b.genome).iloc[-1].items()}
        lines.append(bot_plan(b, scores, latest, cfg, news_z, market_ok))
    head = [f"Market weather: {'calm' if market_ok else 'stormy'} (S&P 500 {'above' if market_ok else 'below'} its 200-day average)"]
    if news_z is not None:
        head.append(f"News mood: {'upbeat' if news_z > 0.5 else 'gloomy' if news_z < -0.5 else 'normal'}")
    today = pd.Timestamp.now(tz="America/New_York")
    if state.get("last_month") and state["last_month"] != today.strftime("%Y-%m"):
        head.append("Today is judging day: the worst bot of last month gets fired and rich bots build kids")
    buys = sum(l.count("BUY ") for l in lines)
    sells = sum(l.count("SELL ") for l in lines)
    title = f"Bot plans: {buys} buy, {sells} sell"
    body = "\n".join(head + [""] + lines + ["", "Trades happen in the afternoon, when the daily run starts (after 2:30pm ET). Plans use yesterday's prices."])
    print(title)
    print(body)
    notify.send(title, body, tags="sunrise")


if __name__ == "__main__":
    main()
