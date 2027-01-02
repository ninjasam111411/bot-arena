"""Core rules shared by the simulator and the live runner.

A bot = a genome (its strategy "DNA") + a wallet (cash + up to `slots` holdings at once).
"""
from __future__ import annotations

import copy
import math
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
        # how many different things it holds at once (spreading out = smaller swings)
        "slots": rng.randint(1, 5),
        # how it splits money between holdings: equal, or by risk (less in wild assets)
        "sizing": rng.choice(["equal", "risk"]),
        # fear gauge: "on" = stay out when the VIX fear index is above fear_max
        "fear_gate": rng.choice(["off", "off", "on"]),
        "fear_max": round(rng.uniform(18, 45), 1),
    }


def make_council(members: list[dict]) -> dict:
    """One bot whose decisions are a majority vote of several good bots."""
    members = [copy.deepcopy({k: v for k, v in m.items() if k != "members"}) for m in members if m.get("strategy") != "council"][:5]
    assets = sorted({a for m in members for a in m.get("assets", [])})
    return {"strategy": "council", "members": members, "lookback": 20, "lookback2": 50, "entry": 0.05,
            "stop_loss": 0.2, "take_profit": 1.0, "risk": 1.0, "hold_max": 60, "assets": assets,
            "news_mode": "off", "news_threshold": 0.5, "reproduce_at": 60.0, "weather": "off",
            "hold_min": 5, "slots": 3, "sizing": "risk", "fear_gate": "off", "fear_max": 35.0}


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
            out.append(dict(base, assets=assets, weather=weather, lookback=120, slots=len(assets)))
    return out


def research_bots(universe: list[str]) -> dict:
    """Bots built from well-studied, published ideas with FIXED settings (not tuned on our data,
    so they can't be overfit by our own searching).
    - gem: Antonacci's Global Equities Momentum (dual momentum): if US stocks rose over 12 months,
      hold whichever of US / international stocks rose more; otherwise hold bonds. Checked monthly.
    - trend_ensemble: trend-following averaged over 1, 3, 6 and 12 months (AQR's "century of
      evidence" style) instead of one tuned lookback; holds the 3 strongest uptrends."""
    base = {"lookback": 252, "lookback2": 21, "entry": 0.0, "stop_loss": 0.6, "take_profit": 99.0, "risk": 1.0,
            "hold_max": 100000, "news_mode": "off", "news_threshold": 0.5, "reproduce_at": 60.0,
            "hold_min": 21, "weather": "off", "protected": True}
    etfs = [a for a in ["SPY", "QQQ", "DIA", "IWM", "EFA", "EEM", "GLD", "SLV", "IEF", "TLT", "XLE", "XLF", "XLK",
                        "XLV", "XLP", "XLU", "XLY", "VNQ"] if a in universe]
    return {
        "gem": dict(base, strategy="gem", assets=["SPY", "EFA", "IEF"], slots=1),
        "trend_ensemble": dict(base, strategy="trend_ensemble", assets=etfs, slots=3, sizing="risk"),
    }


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
    if structural and rng.random() < 0.2:
        g["slots"] = int(min(8, max(1, g.get("slots", 1) + rng.choice([-1, 1]))))
    g.setdefault("slots", 1)
    if structural and rng.random() < 0.1:
        g["sizing"] = rng.choice(["equal", "risk"])
    if structural and rng.random() < 0.1:
        g["fear_gate"] = rng.choice(["off", "on"])
    g["fear_max"] = nudge(g.get("fear_max", 30.0), 15.0, 60.0)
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
    position: dict | None = None  # legacy single holding (old saves); moved into positions on load
    donated: float = 0.0
    month_start: float = 20.0  # value at the start of this month (for smart tweaks)
    trades: list = field(default_factory=list)  # [[date, "buy"/"sell", symbol, price], ...]
    history: list = field(default_factory=list)  # [[date, equity], ...]
    positions: list = field(default_factory=list)  # [{symbol, qty, entry_price, entry_date, days}, ...]

    def __post_init__(self):
        if self.position:  # migrate old one-holding saves
            self.positions = [self.position] + [p for p in self.positions if p["symbol"] != self.position["symbol"]]
            self.position = None

    def holding(self, symbol: str) -> dict | None:
        for p in self.positions:
            if p["symbol"] == symbol:
                return p
        return None

    def equity(self, prices) -> float:
        v = self.cash
        for p in self.positions:
            px = prices.get(p["symbol"], p["entry_price"])
            if px is None or px != px:  # missing / NaN -> use what it paid
                px = p["entry_price"]
            v += p["qty"] * px
        return v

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
    if s == "gem":
        out = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        if not all(c in prices for c in ("SPY", "EFA", "IEF")):
            return out
        r = prices[["SPY", "EFA", "IEF"]] / prices[["SPY", "EFA", "IEF"]].shift(252) - 1
        stocks_up = r["SPY"] > 0
        us_best = r["SPY"] >= r["EFA"]
        out[["SPY", "EFA", "IEF"]] = -1.0
        out.loc[stocks_up & us_best, "SPY"] = 1.0
        out.loc[stocks_up & ~us_best, "EFA"] = 1.0
        out.loc[~stocks_up & r["SPY"].notna(), "IEF"] = 1.0
        return out
    if s == "trend_ensemble":
        votes = sum(np.sign(prices / prices.shift(L) - 1) for L in (21, 63, 126, 252)) / 4
        mom12_1 = prices.shift(21) / prices.shift(252) - 1  # classic 12-month momentum skipping the last month
        tie = mom12_1.rank(axis=1, pct=True) * 0.01
        return votes - 0.49 + tie - e
    if s == "council":
        # a team vote: what share of the member bots like each asset today (above 50% = majority)
        votes = None
        strength = None
        for m in genome.get("members", []):
            sf = score_frame(prices, m)
            v = (sf > 0).astype(float)
            r = sf.rank(axis=1, pct=True)  # how strongly this member likes each asset vs the rest
            votes = v if votes is None else votes + v
            strength = r if strength is None else strength.add(r, fill_value=0)
        if votes is None:
            return pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        n = len(genome["members"])
        # ties (e.g. many assets every member likes) are broken by how strongly they like them,
        # never by alphabet; the tie-break is far smaller than one vote
        tie = (strength / n).fillna(0) * 0.01
        return votes / n - 0.5 - e + tie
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


def _exit_reason(bot: Bot, pos: dict, scores, prices, cfg, stormy: bool):
    g = bot.genome
    p = prices.get(pos["symbol"])
    if p is None or np.isnan(p):
        return False
    change = p / pos["entry_price"] - 1
    stop = min(g["stop_loss"], cfg.get("max_stop_loss", 0.25))  # hard cap: no bot rides a loss past 25%
    if change <= -stop or stormy:  # safety exits always work
        return True
    trail = cfg.get("trailing_stop", 0)
    if trail:  # sell if it falls this far from its best price since we bought it
        pos["peak"] = max(pos.get("peak", pos["entry_price"]), p)
        if p <= pos["peak"] * (1 - trail):
            return True
    if pos["days"] < g.get("hold_min", 1):  # patience: fewer trades = fewer fees
        return False
    if g["strategy"] == "hold":  # patient: only a huge win ends it
        return change >= g["take_profit"]
    sc = scores.get(pos["symbol"], np.nan)
    return change >= g["take_profit"] or pos["days"] >= g["hold_max"] or not (sc > 0)


def decide(bot: Bot, scores, prices, cfg: dict, news_z: float | None = None, market_ok: bool | None = None,
           vols=None, fear: float | None = None, taken: set | None = None):
    """Today's actions for one bot: a list of ('sell', symbol) and ('buy', symbol, dollars).

    The bot can hold up to `slots` things at once (its DNA decides, 1-5).
    market_ok = the "market weather": True when the S&P 500 is above its 200-day average."""
    g = bot.genome
    stormy = g.get("weather") == "on" and market_ok is False
    # fear gauge (VIX): bots with the fear gene stay out when the market is panicking
    if g.get("fear_gate") == "on" and fear is not None and fear == fear and fear > g.get("fear_max", 30):
        stormy = True
    actions = [("sell", p["symbol"]) for p in bot.positions if _exit_reason(bot, p, scores, prices, cfg, stormy)]
    if stormy or not news_allows_buy(g, news_z):
        return actions
    slots = max(1, int(g.get("slots", 1)))
    free = slots - (len(bot.positions) - len(actions))
    if free <= 0:
        return actions
    held = {p["symbol"] for p in bot.positions}
    if taken and cfg.get("no_crowding"):  # don't pile into what a teammate already owns
        held = held | taken
    candidates = [c for c in (list(scores.keys()) if cfg.get("scan_all") else g["assets"]) if c not in held]
    if hasattr(scores, "top_of"):  # fast path used by the simulator
        picks = scores.top_of(candidates, prices, free)
    else:
        ranked = []
        for sym in candidates:
            sc = scores.get(sym, np.nan)
            if sc is not None and not np.isnan(sc) and sc > 0 and not np.isnan(prices.get(sym, np.nan)):
                ranked.append((sc, sym))
        picks = [sym for _, sym in sorted(ranked, key=lambda t: t[0], reverse=True)[:free]]
    if not picks:
        return actions
    cents = lambda x: math.floor(x * 100) / 100  # round DOWN so it never spends more than it has
    budget = bot.cash * g["risk"]
    weights = [1.0] * len(picks)
    if g.get("sizing") == "risk" and vols is not None:
        # bet less on wild assets, more on steady ones
        v = [vols.get(sym, np.nan) for sym in picks]
        if all(x == x and x > 0 for x in v):
            weights = [1 / x for x in v]
    tot = sum(weights)
    orders = [(sym, cents(budget * w / tot)) for sym, w in zip(picks, weights)]
    orders = [(sym, d) for sym, d in orders if d >= cfg["min_order"]]
    if not orders:  # not enough cash to split: put it into the best one
        d = cents(budget)
        orders = [(picks[0], d)] if d >= cfg["min_order"] else []
    return actions + [("buy", sym, d) for sym, d in orders]


def cost_for(symbol: str, cfg: dict) -> float:
    """Real-world cost of one buy or sell (price gap between buyers and sellers + slippage).
    Crypto gaps are wider than big stocks and funds."""
    costs = cfg.get("costs") or {}
    if symbol.endswith("-USD"):
        return costs.get("crypto", 0.004)
    return costs.get("default", cfg.get("trading_cost", 0.002))


def apply_fill(bot: Bot, action, price: float, date: str, cfg: dict, qty: float | None = None):
    """Update the bot's wallet after a (real or simulated) fill."""
    cost = cost_for(action[1], cfg)
    if date:
        bot.trades.append([date, action[0], action[1], round(float(price), 4)])
        if len(bot.trades) > 400:
            del bot.trades[:-400]
    if action[0] == "buy":
        dollars = action[2]
        if qty is None:
            qty = dollars * (1 - cost) / price
        bot.cash = round(bot.cash - dollars, 6)
        have = bot.holding(action[1])
        if have:  # adding to something it already holds: average the price
            total = have["qty"] + qty
            have["entry_price"] = (have["qty"] * have["entry_price"] + qty * price) / total
            have["qty"] = total
        else:
            bot.positions.append({"symbol": action[1], "qty": qty, "entry_price": price,
                                  "entry_date": date, "days": 0})
    else:
        have = bot.holding(action[1])
        if not have:
            return
        q = have["qty"] if qty is None else min(qty, have["qty"])
        bot.cash = round(bot.cash + q * price * (1 - cost), 6)
        have["qty"] -= q
        if have["qty"] <= 1e-9:
            bot.positions.remove(have)


def sell_everything(bot: Bot, prices, date, cfg, seller=None):
    for p in list(bot.positions):
        px = seller(bot, p["symbol"], p["qty"]) if seller else prices[p["symbol"]]
        apply_fill(bot, ("sell", p["symbol"]), px, date, cfg)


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
        if worst.positions:  # liquidate everything it holds
            sell_everything(worst, prices, date, cfg, seller)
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
            # free up cash by trimming its biggest holdings
            for pos in sorted(b.positions, key=lambda p: -p["qty"] * prices.get(p["symbol"], p["entry_price"])):
                if b.cash >= start_money:
                    break
                sym = pos["symbol"]
                need = (start_money - b.cash) / (1 - cost)
                sell_qty = min(pos["qty"], need / prices[sym])
                apply_fill(b, ("sell", sym), seller(b, sym, sell_qty), date, cfg, qty=sell_qty)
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
    small = cfg.get("partial_clone_min", 0)  # the first clone may start with what the fired bot left, if under $20
    while pool >= start - 1e-9 or (n == 0 and small and pool >= small):
        start = min(start, pool)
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
        events.append(f"{child.id} born ({label}, ${start:.2f})")
        start = cfg["starting_money_per_bot"]
        n += 1
    if n == 0:
        events.append(f"Not enough in the pool to clone {best.id} (pool ${pool:.2f})")
    for b in bots:
        if b.alive:
            b.month_start = b.equity(prices)
    return round(pool, 6), events
