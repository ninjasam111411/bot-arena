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
         "forecaster": "AI-forecast"}


def bot_plan(b: Bot, scores, latest, cfg, news_z, market_ok) -> str:
    g, name = b.genome, b.id.replace("bot-", "")
    act = decide(copy.deepcopy(b), scores, latest, cfg, news_z, market_ok)
    stormy = g.get("weather") == "on" and market_ok is False
    if b.position:
        p = b.position
        px = latest.get(p["symbol"], p["entry_price"])
        chg = px / p["entry_price"] - 1
        stop = p["entry_price"] * (1 - g["stop_loss"])
        target = p["entry_price"] * (1 + g["take_profit"])
        if act and act[0] == "sell":
            if stormy:
                why = "market weather turned stormy"
            elif chg <= -g["stop_loss"]:
                why = "safety stop hit"
            elif chg >= g["take_profit"]:
                why = "profit target reached"
            elif p["days"] + 1 >= g["hold_max"]:
                why = "held long enough"
            else:
                why = "its signal faded"
            return f"{name}: SELL {p['symbol']} ({chg:+.1%}) - {why}"
        wait = max(0, g.get("hold_min", 1) - p["days"] - 1)
        extra = f", must hold {wait} more day{'s' if wait != 1 else ''}" if wait else ""
        return (f"{name}: keep {p['symbol']} ({chg:+.1%}) - sells below ${stop:,.2f} "
                f"or above ${target:,.2f}{extra}")
    if act and act[0] == "buy":
        return f"{name}: BUY ${act[2]:.2f} of {act[1]} - best {PLAIN.get(g['strategy'], '')} signal"
    if stormy:
        return f"{name}: stay in cash - market weather is stormy"
    if g.get("news_mode", "off") != "off" and news_z is not None:
        return f"{name}: stay in cash - waiting for the right news mood"
    return f"{name}: stay in cash - nothing passes its {PLAIN.get(g['strategy'], '')} test yet"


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
    buys = sum(" BUY " in l for l in lines)
    sells = sum(" SELL " in l for l in lines)
    title = f"Bot plans: {buys} buy, {sells} sell, {len(lines) - buys - sells} wait"
    body = "\n".join(head + [""] + lines + ["", "Trades happen around 3:07pm ET. Plans use yesterday's prices."])
    print(title)
    print(body)
    notify.send(title, body, tags="sunrise")


if __name__ == "__main__":
    main()
