"""Crash watch: runs every hour while the market is open (and every few hours on
weekends for crypto). Between the once-a-day trading runs it:

- sells any holding that has hit its safety stop (never more than a 25% loss),
- sells any holding that dropped 8%+ today,
- sells stocks if the S&P 500 is down 4%+ today (crash brake),
- sends an alert if the S&P 500 is down 2%+ today.

Buying stays in the daily run, where the dip-buying bots can pick up bargains.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arena import notify
from arena.engine import Bot, apply_fill
from live import is_crypto, pick_broker

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state" / "arena.json"


def latest_prices(tickers):
    import yfinance as yf
    df = yf.download(sorted(set(tickers)), period="5d", interval="30m", auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(sorted(set(tickers))[0])
    now = {c: float(df[c].dropna().iloc[-1]) for c in df.columns if df[c].notna().any()}
    daily = yf.download(sorted(set(tickers)), period="10d", interval="1d", auto_adjust=True, progress=False)["Close"]
    if isinstance(daily, pd.Series):
        daily = daily.to_frame(sorted(set(tickers))[0])
    from arena.market import now_et
    today = now_et().normalize().tz_localize(None)
    prev = {}
    for c in daily.columns:
        s = daily[c].dropna()
        s = s[s.index < today]
        if len(s):
            prev[c] = float(s.iloc[-1])
    return now, prev


def main():
    if not STATE.exists():
        return
    cfg = json.loads((ROOT / "config.json").read_text())
    cw = cfg.get("crash_watch", {})
    state = json.loads(STATE.read_text())
    bots = [Bot.from_dict(b) for b in state["bots"]]
    held = [(b, p) for b in bots if b.alive for p in list(b.positions)]
    from arena.market import corporate_actions, is_market_day, today_et
    weekend = not is_market_day()  # weekends and holidays: only crypto moves
    events = []
    today = today_et()
    corporate_actions(bots, lambda m: events.append(f"{today}: {m}"), pay_dividends=state.get("mode", "dryrun") == "dryrun")
    tickers = ["SPY"] + [p["symbol"] for _, p in held]
    now, prev = latest_prices(tickers)
    spy_day = now.get("SPY", np.nan) / prev.get("SPY", np.nan) - 1 if not weekend else 0.0
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    broker = pick_broker(cfg.get("mode", "dryrun") if (json.loads((ROOT / "state" / "trust.json").read_text()).get("passed")
                                                         if (ROOT / "state" / "trust.json").exists() else False) else "dryrun",
                         now, print)
    sold = []
    for b, pos in held:
        sym = pos["symbol"]
        if weekend and not is_crypto(sym):
            continue
        px = now.get(sym)
        if px is None or not broker.can_trade(sym):
            continue
        change = px / pos["entry_price"] - 1
        day = px / prev[sym] - 1 if sym in prev else 0.0
        known = (state.get("last_prices") or {}).get(sym)
        if known and px / known < 0.65 and day > -0.2:  # probably a split Yahoo hasn't listed yet, not a crash
            print(f"{sym}: {px:.2f} vs {known:.2f} last run looks like a split - leaving it alone")
            continue
        stop = min(b.genome["stop_loss"], cfg.get("max_stop_loss", 0.25))
        why = None
        if change <= -stop:
            why = f"safety stop ({change:+.1%} since buying)"
        elif day <= -cw.get("position_day_drop_sell", 0.08):
            why = f"dropped {day:.1%} today"
        elif not is_crypto(sym) and spy_day <= -cw.get("market_drop_sell", 0.04):
            why = f"crash brake (S&P 500 {spy_day:+.1%} today)"
        if why:
            try:
                fill = broker.sell(sym, pos["qty"])
                apply_fill(b, ("sell", sym), fill, today, cfg)
                msg = f"{b.id} sold {sym} at {fill:,.2f}: {why}, now ${b.cash:.2f}"
                events.append(f"{today}: CRASH WATCH - {msg}")
                sold.append(msg.replace("bot-", ""))
            except Exception as e:
                events.append(f"{today}: CRASH WATCH - {b.id} could not sell {sym}: {e}")
    alert_needed = (not weekend and spy_day <= -cw.get("market_drop_alert", 0.02)
                    and state.get("last_drop_alert") != today)
    if events or alert_needed:
        state["bots"] = [b.to_dict() for b in bots]
        state["events"] = (state.get("events", []) + events)[-500:]
        if alert_needed:
            state["last_drop_alert"] = today
        state["updated"] = stamp
        STATE.write_text(json.dumps(state, indent=1))
        lines = []
        if not weekend:
            lines.append(f"S&P 500 is {spy_day:+.1%} today.")
        lines += sold or ["No bot needed to sell."]
        title = ("Crash watch: market dropping" if alert_needed else "Crash watch: safety sells")
        if sold or alert_needed:
            notify.send(title, "\n".join(lines), tags="rotating_light", priority="high")
        try:
            from arena import office
            office.build(state)
        except Exception as e:
            print(f"office rebuild skipped: {e}")
    print(f"S&P 500 today {spy_day:+.2%}; checked {len(held)} holdings; sold {len(sold)}")


if __name__ == "__main__":
    main()
