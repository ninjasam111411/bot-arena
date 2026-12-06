"""Core rules shared by the simulator and the live runner.

A bot = a genome (its strategy "DNA") + a wallet (cash + at most one position).
"""
from __future__ import annotations

import copy
import random
import string
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

STRATEGIES = ["momentum", "mean_reversion", "trend", "breakout", "hold", "quality_momentum", "forecaster"]

_FORECASTS = None


def ai_forecasts() -> pd.DataFrame:
    """Blended 5-day forecast from the AI models (Chronos + Kronos), one column per ticker.
    Where the two models disagree on direction, the blend is 0 (no conviction)."""
    global _FORECASTS
    if _FORECASTS is None:
        from pathlib import Path
        p = Path(__file__).resolve().parent.parent / "data" / "forecasts.csv"
        if not p.exists():
            _FORECASTS = pd.DataFrame()
        else:
            f = pd.read_csv(p, parse_dates=["date"])
            ch = f.pivot_table(index="date", columns="ticker", values="chronos") if "chronos" in f else None
            kr = f.pivot_table(index="date", columns="ticker", values="kronos") if "kronos" in f else None
            if ch is not None and kr is not None:
                kr = kr.reindex(index=ch.index.union(kr.index), columns=ch.columns.union(kr.columns))
                ch = ch.reindex(index=kr.index, columns=kr.columns)
                both = (ch + kr) / 2
                agree = np.sign(ch) == np.sign(kr)
                blend = both.where(agree, 0.0).where(kr.notna(), ch).where(ch.notna(), kr)
            else:
                blend = ch if ch is not None else kr
            _FORECASTS = blend if blend is not None else pd.DataFrame()
    return _FORECASTS


# ---------------------------------------------------------------- genome ----

def new_id(rng: random.Random) -> str:
    return "bot-" + "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(5))


def random_genome(rng: random.Random, universe: list[str]) -> dict:
    k = rng.randint(3, len(universe))
    return {
        "strategy": rng.choice(STRATEGIES),
        "lookback": rng.randint(3, 120),
        "lookback2": rng.randint(20, 200),
        "entry": round(rng.uniform(0.0, 0.15), 4),
        "stop_loss": round(rng.uniform(0.02, 0.30), 4),
        "take_profit": round(rng.uniform(0.03, 3.0), 4),
        "risk": round(rng.uniform(0.3, 1.0), 3),
        "hold_max": rng.randint(1, 60),
        "assets": sorted(rng.sample(universe, k)),
        # news mood: off = ignore, follow = only buy when news is upbeat,
        # contrarian = only buy when news is gloomy ("buy the fear")
        "news_mode": rng.choice(["off", "off", "follow", "contrarian"]),
        "news_threshold": round(rng.uniform(0.0, 1.5), 3),
        # how much money before this bot spends $20 building a child bot
        "reproduce_at": round(rng.uniform(40, 120), 2),
        # market weather: "on" = sit in cash while the S&P 500 is below its 200-day average
        "weather": rng.choice(["off", "on"]),
        # never sell before this many days (except the safety stop) - cuts fees
        "hold_min": rng.randint(1, 20),
    }


def index_holders() -> list[dict]:
    """Starter bots that simply hold a broad index (the thing most bots fail to beat).
    Seeding them means evolution only moves away from 'just hold the market' if
    something really does better."""
    base = {"strategy": "hold", "lookback": 60, "lookback2": 100, "entry": 0.0, "stop_loss": 0.6,
            "take_profit": 5.0, "risk": 1.0, "hold_max": 60, "news_mode": "off", "news_threshold": 0.5,
            "reproduce_at": 60.0, "hold_min": 20}
    out = []
    for assets in (["SPY"], ["QQQ"], ["SPY", "QQQ"], ["SPY", "QQQ", "DIA", "GLD"]):
        for weather in ("off", "on"):
            out.append(dict(base, assets=assets, weather=weather, lookback=120))
    return out


def mutate(genome: dict, rng: random.Random, universe: list[str], strength: float = 0.25,
           structural: bool = True) -> dict:
    """structural=False keeps the strategy and asset list (only fine-tunes numbers):
    used with real money, where big random experiments cost real dollars."""
    g = copy.deepcopy(genome)

    def nudge_int(v, lo, hi):
        return int(min(hi, max(lo, round(v * (1 + rng.gauss(0, strength))))))

    def nudge(v, lo, hi):
        return round(min(hi, max(lo, v * (1 + rng.gauss(0, strength)) + rng.gauss(0, 0.005))), 4)

    if structural and rng.random() < 0.1:
        g["strategy"] = rng.choice(STRATEGIES)
    g["lookback"] = nudge_int(g["lookback"], 3, 120)
    g["lookback2"] = nudge_int(g["lookback2"], 20, 200)
    g["entry"] = nudge(g["entry"], 0.0, 0.3)
    g["stop_loss"] = nudge(g["stop_loss"], 0.02, 0.6)
    g["take_profit"] = nudge(g["take_profit"], 0.03, 5.0)
    g["risk"] = nudge(g["risk"], 0.2, 1.0)
    g["hold_max"] = nudge_int(g["hold_max"], 1, 90)
    if structural and rng.random() < 0.1:
        g["news_mode"] = rng.choice(["off", "follow", "contrarian"])
    g["news_threshold"] = nudge(g.get("news_threshold", 0.5), 0.0, 2.5)
    g.setdefault("news_mode", "off")
    g["reproduce_at"] = nudge(g.get("reproduce_at", 40.0), 40.0, 300.0)
    if (structural and rng.random() < 0.1) or "weather" not in g:
        g["weather"] = rng.choice(["off", "on"])
    g["hold_min"] = nudge_int(g.get("hold_min", 1), 1, 40)
    if structural and rng.random() < 0.3:  # add or drop one asset it is allowed to trade
        assets = set(g["assets"])
        if rng.random() < 0.5 and len(assets) > 2:
            assets.discard(rng.choice(sorted(assets)))
        else:
            assets.add(rng.choice(universe))
        g["assets"] = sorted(assets)
    return g


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    """Child gets each setting from one parent or the other."""
    keys = (set(a) | set(b)) - {"assets", "protected"}  # older bots may lack newer genes
    child = {}
    for k in keys:
        src = a if (rng.random() < 0.5 and k in a) or k not in b else b
        child[k] = copy.deepcopy(src[k])
    pool = sorted(set(a["assets"]) | set(b["assets"]))
    both = set(a["assets"]) & set(b["assets"])
    picked = set(both) | {x for x in pool if rng.random() < 0.5}
    child["assets"] = sorted(picked) if len(picked) >= 2 else pool
    return child


def smart_strength(best_return: float) -> float:
    """Winning big -> tiny tweaks. Losing -> bigger changes to explore."""
    if best_return > 0.05:
        return 0.08
    if best_return > 0.0:
        return 0.15
    return 0.35


# ----------------------------------------------------------------- bots -----

@dataclass
class Bot:
    id: str
    genome: dict
    cash: float
    born: str
    parent: str | None = None
    generation: int = 0
    alive: bool = True
    died: str | None = None
    death_reason: str | None = None
    position: dict | None = None  # {symbol, qty, entry_price, entry_date, days}
    donated: float = 0.0
    month_start: float = 20.0  # value at the start of this month (for smart tweaks)
    trades: list = field(default_factory=list)  # [[date, "buy"/"sell", symbol, price], ...]
    history: list = field(default_factory=list)  # [[date, equity], ...]

    def equity(self, prices: dict[str, float]) -> float:
        if not self.position:
            return self.cash
        p = prices.get(self.position["symbol"], self.position["entry_price"])
        return self.cash + self.position["qty"] * p

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Bot(**d)


# --------------------------------------------------------------- signals ----

def score_frame(prices: pd.DataFrame, genome: dict) -> pd.DataFrame:
    """Higher score = stronger buy signal. A score above 0 means 'passes'."""
    s, lb, lb2, e = genome["strategy"], genome["lookback"], genome["lookback2"], genome["entry"]
    if s == "momentum":
        raw = prices / prices.shift(lb) - 1
        return raw - e
    if s == "mean_reversion":
        ma = prices.rolling(lb).mean()
        sd = prices.rolling(lb).std()
        z = (prices - ma) / sd
        return -z - (e * 20)  # entry 0..0.15 -> z threshold 0..3
    if s == "trend":
        fast, slow = min(lb, lb2), max(lb, lb2) + 1
        raw = prices.rolling(fast).mean() / prices.rolling(slow).mean() - 1
        return raw - e / 3
    if s == "quality_momentum":
        # smooth climbs beat jumpy ones: return divided by how bumpy the ride was
        # (a classic factor from quant research, like Qlib's Alpha158 set)
        r = prices / prices.shift(lb) - 1
        vol = prices.pct_change().rolling(lb).std() * np.sqrt(lb)
        return r / vol.replace(0, np.nan) - e * 10
    if s == "forecaster":
        # trade on what the AI forecasters (Chronos + Kronos) expect over the next 5 days
        f = ai_forecasts()
        if f.empty:
            return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        f = f.reindex(columns=prices.columns)
        f = f.reindex(f.index.union(prices.index)).ffill(limit=6).reindex(prices.index)
        return f - e / 5
    if s == "hold":
        # pick the asset with the best long-run climb, then just sit on it
        raw = prices / prices.shift(lb) - 1
        return raw - e
    if s == "breakout":
        prev_high = prices.shift(1).rolling(lb).max()
        raw = prices / prev_high - 1
        return raw + e / 5  # tolerance below the old high
    raise ValueError(s)


def news_allows_buy(genome: dict, news_z: float | None) -> bool:
    mode = genome.get("news_mode", "off")
    if mode == "off" or news_z is None or np.isnan(news_z):
        return True  # no news data -> news genes stay neutral
    thr = genome.get("news_threshold", 0.5)
    return news_z > thr if mode == "follow" else news_z < -thr


def decide(bot: Bot, scores: dict[str, float], prices: dict[str, float], cfg: dict,
           news_z: float | None = None, market_ok: bool | None = None):
    """Return ('sell', symbol) / ('buy', symbol, dollars) / None for today.

    market_ok = the "market weather": True when the S&P 500 is above its
    200-day average (calm/rising), False when below (stormy)."""
    g = bot.genome
    stormy = g.get("weather") == "on" and market_ok is False
    hold_min = g.get("hold_min", 1)
    if bot.position:
        pos = bot.position
        p = prices.get(pos["symbol"])
        if p is None or np.isnan(p):
            return None
        change = p / pos["entry_price"] - 1
        stop = min(g["stop_loss"], cfg.get("max_stop_loss", 0.25))  # hard cap: no bot rides a loss past 25%
        if change <= -stop or stormy:  # safety exits always work
            return ("sell", pos["symbol"])
        if pos["days"] < hold_min:  # patience: fewer trades = fewer fees
            return None
        if g["strategy"] == "hold":  # patient: only a huge win ends it
            return ("sell", pos["symbol"]) if change >= g["take_profit"] else None
        sc = scores.get(pos["symbol"], np.nan)
        if (change >= g["take_profit"] or pos["days"] >= g["hold_max"] or not (sc > 0)):
            return ("sell", pos["symbol"])
        return None

    if stormy or not news_allows_buy(g, news_z):
        return None
    best, best_score = None, 0.0
    candidates = list(scores.keys()) if cfg.get("scan_all") else g["assets"]
    if hasattr(scores, "best_of"):  # fast path used by the simulator
        best = scores.best_of(candidates, prices)
    else:
        for sym in candidates:
            sc = scores.get(sym, np.nan)
            if sc is not None and not np.isnan(sc) and sc > best_score and not np.isnan(prices.get(sym, np.nan)):
                best, best_score = sym, sc
    if best is None:
        return None
    dollars = round(bot.cash * g["risk"], 2)
    if dollars < cfg["min_order"]:
        return None
    return ("buy", best, dollars)


def apply_fill(bot: Bot, action, price: float, date: str, cfg: dict, qty: float | None = None):
    """Update the bot's wallet after a (real or simulated) fill."""
    cost = cfg["trading_cost"]
    if date:
        bot.trades.append([date, action[0], action[1], round(float(price), 4)])
        if len(bot.trades) > 400:
            del bot.trades[:-400]
    if action[0] == "buy":
        dollars = action[2]
        if qty is None:
            qty = dollars * (1 - cost) / price
        bot.cash = round(bot.cash - dollars, 6)
        bot.position = {"symbol": action[1], "qty": qty, "entry_price": price,
                        "entry_date": date, "days": 0}
    else:
        q = bot.position["qty"]
        bot.cash = round(bot.cash + q * price * (1 - cost), 6)
        bot.position = None


def check_death(bot: Bot, prices, date, cfg):
    if bot.alive and bot.equity(prices) < cfg["death_balance"]:
        bot.alive = False
        bot.died = date
        bot.death_reason = "ran out of money"
        return True
    return False


# --------------------------------------------------------- monthly rules ----

def monthly_cycle(bots: list[Bot], pool: float, prices: dict, date: str,
                  rng: random.Random, cfg: dict, universe: list[str], seller=None):
    """Delete the worst, collect $20 donations, then spawn bots from the pool.

    The first new bot is a mutated clone of the best. Extra bots (if the pool
    allows) alternate between children of the top 2 and brand-new explorers.
    Returns (pool, events).
    """
    events = []
    cost = cfg["trading_cost"]
    # seller(bot, symbol, qty) -> fill price. Live mode passes a real broker sell.
    seller = seller or (lambda b, sym, q: prices[sym])
    alive = [b for b in bots if b.alive]
    if not alive:
        return pool, ["Everyone is dead. Arena over."]
    # ranked by THIS MONTH's profit: holding cash is fine, being the worst is not
    alive.sort(key=lambda b: b.equity(prices) / max(b.month_start, 0.01), reverse=True)
    best = alive[0]

    if len(alive) >= 2:
        worst = alive[-1]
        left = worst.equity(prices)
        if worst.position:  # liquidate
            sym = worst.position["symbol"]
            apply_fill(worst, ("sell", sym), seller(worst, sym, worst.position["qty"]), date, cfg)
            left = worst.cash
        pool += left
        worst.cash = 0.0
        worst.alive, worst.died, worst.death_reason = False, date, "deleted (worst this month)"
        events.append(f"{worst.id} deleted: worst profit this month (${left:.2f} back to the pool)")
        alive = alive[:-1]

    # Rich bots build their OWN new bots: a child that copies the parent with
    # small changes, paid for with $20 of the parent's money. Each bot's DNA
    # decides how rich it must be first ("reproduce_at"), so evolution learns
    # whether making kids is worth it.
    start_money = cfg["starting_money_per_bot"]
    max_kids = cfg.get("max_children_per_month", 2)
    cap = cfg.get("max_bots", 30)
    for b in list(alive):
        need_at = max(b.genome.get("reproduce_at", cfg["donation_threshold"]), 2 * start_money)
        kids = 0
        while (kids < max_kids and b.equity(prices) >= need_at and b.equity(prices) - start_money >= start_money
               and sum(x.alive for x in bots) < cap):
            if b.cash < start_money and b.position:  # sell part of the position to free cash
                sym = b.position["symbol"]
                need = (start_money - b.cash) / (1 - cost)
                sell_qty = min(b.position["qty"], need / prices[sym])
                fill_px = seller(b, sym, sell_qty)
                b.position["qty"] -= sell_qty
                b.cash += sell_qty * fill_px * (1 - cost)
                if b.position["qty"] <= 1e-9:
                    b.position = None
            if b.cash < start_money - 1e-6:
                break
            b.cash -= start_money
            b.donated += start_money
            ret = b.equity(prices) / max(b.month_start, 0.01) - 1
            careful = cfg.get("careful_evolution", True)
            child = Bot(id=new_id(rng), genome=mutate(b.genome, rng, universe,
                                                      min(smart_strength(ret), 0.1) if careful else smart_strength(ret),
                                                      structural=not careful),
                        cash=start_money, born=date, parent=b.id, generation=b.generation + 1)
            bots.append(child)
            kids += 1
            events.append(f"{b.id} built its own new bot {child.id} with $20 of its profit")

    best_ret = best.equity(prices) / max(best.month_start, 0.01) - 1
    strength = smart_strength(best_ret)
    n = 0
    start = cfg["starting_money_per_bot"]
    while pool >= start - 1e-9:
        second = alive[1] if len(alive) > 1 else None
        if n == 0:
            careful = cfg.get("careful_evolution", True)
            parent, g = best, mutate(best.genome, rng, universe, min(strength, 0.1) if careful else strength,
                                     structural=not careful)
            label = f"clone of {best.id}, {'tiny' if strength < 0.1 else 'small' if strength < 0.2 else 'big'} tweaks"
        elif n % 2 == 1 and second:
            parent = best
            g = mutate(crossover(best.genome, second.genome, rng), rng, universe, 0.1,
                       structural=not cfg.get("careful_evolution", True))
            label = f"mix of {best.id} + {second.id}"
        elif not cfg.get("careful_evolution", True):
            parent, g, label = None, random_genome(rng, universe), "new explorer"
        else:  # careful mode: no random experiments with real money - another copy of the best
            parent, g = best, mutate(best.genome, rng, universe, 0.08, structural=False)
            label = f"clone of {best.id}, tiny tweaks"
        child = Bot(id=new_id(rng), genome=g, cash=start, born=date,
                    parent=parent.id if parent else None,
                    generation=(parent.generation + 1) if parent else 0)
        bots.append(child)
        pool -= start
        events.append(f"{child.id} born ({label})")
        n += 1
    if n == 0:
        events.append(f"Not enough in the pool to clone {best.id} (pool ${pool:.2f})")
    for b in bots:
        if b.alive:
            b.month_start = b.equity(prices)
    return round(pool, 6), events
