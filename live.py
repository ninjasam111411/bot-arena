"""Step 2: the daily run. GitHub Actions calls this once per weekday.

Each bot looks at fresh prices, maybe buys or sells, and on the first run of a
new month the arena rules happen (worst deleted, donations, best cloned).
"""
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arena import report
from arena.engine import Bot, apply_fill, check_death, decide, monthly_cycle, score_frame
from arena import audit
from arena.market import corporate_actions, is_market_day, now_et, today_et
from arena.news import collect, news_signal

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state" / "arena.json"


def alpaca_symbol(sym: str) -> str:
    return sym.replace("-USD", "/USD") if sym.endswith("-USD") else sym


def is_crypto(sym: str) -> bool:
    return sym.endswith("-USD")


# ---------------------------------------------------------------- brokers ---

class DryRun:
    """Pretend fills at today's real price. No account needed."""
    name = "dryrun"

    def __init__(self, prices):
        self.prices = prices

    def can_trade(self, sym):
        return is_crypto(sym) or is_market_day()  # stock market is closed on weekends and holidays

    def buy(self, sym, dollars):
        p = self.prices[sym]
        return p, None  # qty worked out by apply_fill

    def sell(self, sym, qty):
        return self.prices[sym]


class Alpaca:
    def __init__(self, paper: bool):
        from alpaca.trading.client import TradingClient
        self.name = "alpaca_paper" if paper else "alpaca_live"
        self.c = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=paper)
        self.market_open = self.c.get_clock().is_open

    def can_trade(self, sym):
        return is_crypto(sym) or self.market_open

    def _wait(self, order_id):
        for _ in range(30):
            o = self.c.get_order_by_id(order_id)
            if str(o.status).lower().endswith("filled") and o.filled_avg_price:
                return float(o.filled_avg_price), float(o.filled_qty)
            time.sleep(2)
        self.c.cancel_order_by_id(order_id)
        raise RuntimeError("order did not fill in time (cancelled)")

    def _tif(self, sym):
        from alpaca.trading.enums import TimeInForce
        return TimeInForce.GTC if is_crypto(sym) else TimeInForce.DAY

    def buy(self, sym, dollars):
        from alpaca.trading.enums import OrderSide
        from alpaca.trading.requests import MarketOrderRequest
        o = self.c.submit_order(MarketOrderRequest(symbol=alpaca_symbol(sym), notional=round(dollars, 2),
                                                   side=OrderSide.BUY, time_in_force=self._tif(sym)))
        return self._wait(o.id)

    def sell(self, sym, qty):
        from alpaca.trading.enums import OrderSide
        from alpaca.trading.requests import MarketOrderRequest
        try:  # crypto fees can leave slightly less than the ledger says
            held = float(self.c.get_open_position(alpaca_symbol(sym).replace("/", "")).qty_available)
            qty = min(qty, held)
        except Exception:
            pass
        o = self.c.submit_order(MarketOrderRequest(symbol=alpaca_symbol(sym), qty=round(qty, 9),
                                                   side=OrderSide.SELL, time_in_force=self._tif(sym)))
        return self._wait(o.id)[0]


def pick_broker(mode, prices, log):
    has_keys = os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY")
    if mode == "alpaca_live":
        if not has_keys or os.environ.get("ALLOW_LIVE", "").lower() != "yes":
            log("alpaca_live needs Alpaca keys AND the ALLOW_LIVE secret set to 'yes'. Using dryrun.")
            return DryRun(prices)
        return Alpaca(paper=False)
    if mode == "alpaca_paper":
        if not has_keys:
            log("No Alpaca keys found. Using dryrun (pretend trades at real prices).")
            return DryRun(prices)
        return Alpaca(paper=True)
    return DryRun(prices)


# -------------------------------------------------------------------- run ---

def is_weekend() -> bool:
    return pd.Timestamp.now(tz="America/New_York").day_of_week >= 5


def fetch_prices(universe, wait=60):
    """Returns (prices, stocks_ok, fresh symbols). Weekday history (what the bots trained on); on weekends today's
    crypto prices are added as an extra row and stocks stay at Friday's close.

    stocks_ok is False when stocks can't fairly be traded right now: market closed today, not open
    yet, or Yahoo hasn't published today's prices. (In Dec 2026 it was sometimes hours late, and the
    bots silently used yesterday's prices.)"""
    import yfinance as yf
    now = now_et()
    today = now.normalize().tz_localize(None)
    want = is_market_day(now.date()) and now.hour >= 10
    for attempt in range(4):
        full = yf.download(universe, period="400d", auto_adjust=True, progress=False)["Close"]
        full = full.reindex(columns=universe).dropna(axis=1, how="all")
        full = full[full.index <= today]  # after 7pm ET crypto already has a row for tomorrow
        if not want or _has_today(full, today):
            break
        print(f"Today's stock prices are not out yet (try {attempt + 1})")
        if attempt < 3:
            time.sleep(wait)
    if want and not _has_today(full, today):  # second source: the last hourly price of today
        try:
            h = yf.download(list(full.columns), period="1d", interval="1h", auto_adjust=True, progress=False)["Close"]
            h = h[h.index.tz_convert("America/New_York").date == now.date()].ffill()
            if len(h):
                if today not in full.index:
                    full.loc[today] = np.nan
                full.loc[today] = full.loc[today].fillna(h.iloc[-1])
        except Exception as e:
            print(f"Hourly backup prices failed: {e}")
    stocks_ok = want and _has_today(full, today)
    df = full[full.index.day_of_week < 5].ffill(limit=3)
    if is_weekend() and len(full) and full.index[-1].day_of_week >= 5:
        row = df.iloc[-1].copy()
        for c in full.columns:
            if c.endswith("-USD") and not np.isnan(full[c].iloc[-1]):
                row[c] = full[c].iloc[-1]
        df.loc[full.index[-1]] = row
    fresh = {c for c in full.columns if today in full.index and full.at[today, c] == full.at[today, c]}
    return df, stocks_ok, fresh


def _has_today(full, today) -> bool:
    """True when today's row has real prices for nearly every stock, SPY included."""
    if today not in full.index or "SPY" not in full:
        return False
    row = full.loc[today, [c for c in full.columns if not is_crypto(c)]]
    return bool(row.notna().mean() > 0.9 and row["SPY"] == row["SPY"])


def believable(sym, hist) -> bool:
    """A 35%+ jump in one day is either huge news or a bad price. Only trade on it if a second source agrees."""
    s = hist[sym].dropna()
    if len(s) < 2 or abs(s.iloc[-1] / s.iloc[-2] - 1) < 0.35:
        return True
    ratio = s.iloc[-1] / s.iloc[-2]
    if any(abs(ratio * k - 1) < 0.04 for k in (2, 3, 4, 5, 10, 20, 1 / 2, 1 / 5, 1 / 10, 1 / 20)):
        print(f"{sym} moved like a stock split - waiting until Yahoo confirms it")
        return False
    try:
        import yfinance as yf
        h = yf.download(sym, period="5d", interval="1h", auto_adjust=True, progress=False)["Close"].dropna()
        return abs(float(np.asarray(h).ravel()[-1]) / s.iloc[-1] - 1) < 0.05
    except Exception as e:
        print(f"Could not double-check {sym}: {e}")
        return False


def spy_dividends_since(day: str) -> float | None:
    try:
        import yfinance as yf
        d = yf.Ticker("SPY").dividends
        return float(d[[t.strftime("%Y-%m-%d") > day for t in d.index]].sum())
    except Exception as e:
        print(f"SPY dividends skipped: {e}")
        return None


def main():
    if not STATE.exists():
        print("No arena yet. Run the 'Train and release' workflow first.")
        return
    cfg = json.loads((ROOT / "config.json").read_text())
    state = json.loads(STATE.read_text())
    today = today_et()
    if not state.get("et_days"):  # days used to be labelled in UTC, one day ahead for evening runs
        if state.get("last_run"):
            state["last_run"] = str((pd.Timestamp(state["last_run"]) - pd.Timedelta(days=1)).date())
        state["et_days"] = True
    rerun = state.get("last_run") == today
    if rerun and not state.get("needs_rerun") and not os.environ.get("FORCE_RUN"):
        print("Already ran today.")
        return

    events = []
    log = lambda m: (print(m), events.append(f"{today}: {m}"))
    from arena import trust, universe
    cfg = universe.resolve(cfg)
    print(f"Market: {len(cfg['universe'])} assets")
    hist, stocks_ok, fresh = fetch_prices(cfg["universe"])
    if not stocks_ok and is_market_day():
        log("Today's stock prices were not ready - only crypto can trade this run")
    try:  # top up the last few days of news mood (needs NYT_API_KEY)
        collect(str(hist.index[-90].date()), max_calls=15, newest_first=True)
    except Exception as e:
        print(f"News update skipped: {e}")
    from arena.sim import market_weather
    market_ok = bool(market_weather(hist)[-1])
    print(f"Market weather: {'calm (S&P 500 above its 200-day average)' if market_ok else 'stormy (S&P 500 below its 200-day average)'}")
    vols = hist.pct_change(fill_method=None).rolling(20, min_periods=10).std().iloc[-1].to_dict()
    try:
        import yfinance as yf
        vix = float(yf.download("^VIX", period="10d", progress=False)["Close"].dropna().iloc[-1].squeeze())
        print(f"Fear index (VIX): {vix:.1f}")
    except Exception:
        vix = None
    nz = news_signal(hist.index).iloc[-1]
    news_z = None if pd.isna(nz) else float(nz)
    latest = {k: float(v) for k, v in hist.iloc[-1].items() if not np.isnan(v)}
    old_prices = state.get("last_prices") or {}
    for b in state["bots"]:  # a holding missing from today's download keeps its last known price
        for p in b.get("positions") or []:
            if p["symbol"] not in latest and p["symbol"] in old_prices:
                latest[p["symbol"]] = old_prices[p["symbol"]]
                log(f"No price today for {p['symbol']} - using the last known one, not trading it")
            elif p["symbol"] in old_prices and p["symbol"] in fresh and not believable(p["symbol"], hist):
                latest[p["symbol"]] = old_prices[p["symbol"]]
                fresh.discard(p["symbol"])
                log(f"Strange price for {p['symbol']} - keeping the last known one, not trading it")
    tr = trust.evaluate(state, hist["SPY"] if "SPY" in hist else None)
    mode = cfg.get("mode", "dryrun")
    if mode == "alpaca_live" and not tr["passed"] and not cfg.get("override_trust_test"):
        log("Trust test not passed yet - REAL money stays off, bots pretend-trade instead")
        mode = "dryrun"
    broker = pick_broker(mode, latest, log)
    state["mode"] = broker.name
    can_trade = lambda sym: (broker.can_trade(sym) and (is_crypto(sym) or stocks_ok) and sym in fresh
                             and believable(sym, hist))
    bots = [Bot.from_dict(b) for b in state["bots"]]
    corporate_actions(bots, log, pay_dividends=broker.name == "dryrun")
    money_before = audit.total(bots, state.get("pool", 0.0), latest)

    for b in bots:
        if not b.alive:
            continue
        for pos in b.positions:
            pos["days"] += 0 if rerun else 1
        scores = {k: float(v) for k, v in score_frame(hist, b.genome).iloc[-1].items()}
        taken = {p["symbol"] for o in bots if o is not b and o.alive for p in o.positions}
        for act in decide(b, scores, latest, cfg, news_z, market_ok, vols=vols, fear=vix, taken=taken):
            if not can_trade(act[1]):
                continue
            if act[0] == "buy" and any(t[0] == today and t[1] == "sell" and t[2] == act[1] for t in b.trades):
                continue  # the crash watch sold this today: don't buy it straight back and pay fees twice
            try:
                if act[0] == "buy":
                    price, qty = broker.buy(act[1], act[2])
                    apply_fill(b, act, price, today, cfg, qty=qty)
                    log(f"{b.id} bought ${act[2]:.2f} of {act[1]} at {price:,.2f}")
                else:
                    pos = b.holding(act[1])
                    price = broker.sell(act[1], pos["qty"])
                    entry = pos["entry_price"]
                    apply_fill(b, act, price, today, cfg)
                    log(f"{b.id} sold {act[1]} at {price:,.2f} ({(price / entry - 1):+.1%}), now ${b.cash:.2f} cash")
            except Exception as e:  # one bad order should not stop the others
                log(f"{b.id} order for {act[1]} failed: {e}")
        if check_death(b, latest, today, cfg):
            for pos in list(b.positions):
                if can_trade(pos["symbol"]):
                    try:
                        apply_fill(b, ("sell", pos["symbol"]), broker.sell(pos["symbol"], pos["qty"]), today, cfg)
                    except Exception:
                        pass
            state["pool"] = state.get("pool", 0) + max(0.0, b.cash)
            b.cash = 0.0
            log(f"{b.id} ran out of money and died")
        b.history = [h for h in b.history if h[0] != today] + [[today, round(b.equity(latest), 4)]]
        b.history = b.history[-800:]

    month = today[:7]
    if state.get("last_month") and state["last_month"] != month:
        held = {p["symbol"] for b in bots if b.alive for p in b.positions}
        if stocks_ok and all(can_trade(s) for s in held):
            pool, ev = monthly_cycle(bots, state.get("pool", 0.0), latest, today, random.Random(),
                                     cfg, cfg["universe"], seller=lambda bot, sym, qty: broker.sell(sym, qty))
            state["pool"] = pool
            for e in ev:
                log(e)
            state["last_month"] = month
        else:
            log("Market closed - monthly judging moved to the next run")
    else:
        state["last_month"] = month

    for b in bots:
        for pos in b.positions:
            pos.setdefault("bought", today)
    problems = audit.check(money_before, bots, state.get("pool", 0.0), latest, real_fills=broker.name != "dryrun")
    if problems:  # never save books that don't balance
        from arena import notify
        notify.send("Bot Arena stopped: the books don't balance", "Nothing was saved.\n" + "\n".join(problems),
                    tags="rotating_light", priority="high")
        raise SystemExit("AUDIT FAILED: " + "; ".join(problems))

    state["bots"] = [b.to_dict() for b in bots]
    state["events"] = (state.get("events", []) + events)[-500:]
    state["last_prices"] = latest
    state["last_run"] = today
    state["needs_rerun"] = bool(is_market_day() and not stocks_ok)
    if stocks_ok and "SPY" in latest:  # the pretend "80% S&P 500 + 20% bots" plan
        from arena import plan
        cost = cfg.get("costs", {}).get("default", cfg.get("trading_cost", 0.002))
        since = (state.get("plan") or {}).get("start")
        plan.update(state, today, latest["SPY"], sum(b.equity(latest) for b in bots if b.alive) + state.get("pool", 0.0),
                    spy_dividends_since(since) if since else 0.0, cost)
    state["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    STATE.write_text(json.dumps(state, indent=1))
    tr_before = trust.load() or {}
    tr_now = trust.evaluate(state, hist["SPY"] if "SPY" in hist else None)
    trust.save(tr_now)
    try:  # big-moment alerts: trust test passed / lost, and readiness check-ins at 20, 40, 60 days
        from arena import notify
        days = trust.paper_days(state)
        detail = "\n".join(f"{'✓' if c['ok'] else '✗'} {c['name']}: {c['detail']}" for c in tr_now["checks"])
        if tr_now["passed"] and not tr_before.get("passed"):
            notify.send("READY? Bots passed the trust test",
                        "All checks passed. They may be ready for a SMALL real-money test.\n\n" + detail +
                        "\n\nYour call: nothing changes until you switch it on.", tags="tada,moneybag", priority="high")
        elif tr_before.get("passed") and not tr_now["passed"]:
            notify.send("Bots no longer pass the trust test", detail, tags="warning", priority="high")
        if days in (20, 40, 60) and state.get("last_checkin", 0) < days:
            state["last_checkin"] = days
            STATE.write_text(json.dumps(state, indent=1))
            verdict = ("Looking good so far - keep watching." if tr_now["passed"] else
                       "Not ready yet." if days < 60 else
                       "60 days and still not passing: these bots probably can't beat the market. Time to rethink before any real money.")
            notify.send(f"{days}-day check-in: are the bots ready?", verdict + "\n\n" + detail, tags="calendar")
    except Exception as e:
        print(f"milestone alert skipped: {e}")
    try:
        from arena import notify
        title, body = notify.daily_summary(state, events, latest, tr_now)
        happened = any(k in e for e in events for k in ("bought", "sold", "born", "built", "deleted", "died"))
        if not is_weekend():
            notify.send(title, body, tags="chart_with_upwards_trend")
        elif happened:  # weekends: only message when something actually happened
            notify.send("Weekend crypto: " + title, body, tags="coin")
    except Exception as e:
        print(f"notification skipped: {e}")
    tp = ROOT / "state" / "training.json"
    report.build(state, json.loads(tp.read_text()) if tp.exists() else None)
    alive = [b for b in bots if b.alive]
    total = sum(b.equity(latest) for b in alive) + state["pool"]
    print(f"Done. {len(alive)} bots alive, total ${total:.2f}")


if __name__ == "__main__":
    main()
