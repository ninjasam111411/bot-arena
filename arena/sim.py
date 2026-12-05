"""Simulator: train bots on real historical prices, then test the arena rules."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import (STRATEGIES, Bot, apply_fill, check_death, crossover, decide, monthly_cycle, mutate,
                     new_id, random_genome, score_frame)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "prices.csv"


# ------------------------------------------------------------------ data ----

def download_prices(cfg: dict) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(cfg["universe"], start=cfg["data_start"], auto_adjust=True,
                     progress=False)["Close"]
    df = df[cfg["universe"]]
    df = df[df.index.dayofweek < 5]          # weekdays only (stocks + crypto line up)
    df = df.ffill(limit=3)
    DATA.parent.mkdir(exist_ok=True)
    df.to_csv(DATA)
    return df


def load_prices() -> pd.DataFrame:
    return pd.read_csv(DATA, index_col=0, parse_dates=True)


# --------------------------------------------------------------- backtest ---

class ScoreCache:
    def __init__(self, prices: pd.DataFrame):
        self.prices = prices
        self.cache: dict = {}

    def get(self, g: dict) -> np.ndarray:
        key = (g["strategy"], g["lookback"], g["lookback2"], g["entry"])
        if key not in self.cache:
            self.cache[key] = score_frame(self.prices, g).to_numpy()
            if len(self.cache) > 4000:
                self.cache.clear()
        return self.cache[key]


def run_bots(bots: list[Bot], prices: pd.DataFrame, cache: ScoreCache, cfg: dict,
             start: int, end: int, rng: random.Random | None = None,
             monthly: bool = False, universe=None, record=False, pool: float = 0.0,
             news: np.ndarray | None = None):
    """Step bots day by day from index start to end. Signals use today's close
    (and today's news); trades fill at the NEXT day's close (no peeking)."""
    cols = list(prices.columns)
    px = prices.to_numpy()
    dates = prices.index
    events = []
    for t in range(start, end - 1):
        today = dict(zip(cols, px[t]))
        fill = dict(zip(cols, px[t + 1]))
        d_next = str(dates[t + 1].date())
        for b in bots:
            if not b.alive:
                continue
            sc = dict(zip(cols, cache.get(b.genome)[t]))
            act = decide(b, sc, today, cfg, None if news is None else news[t])
            if act and not np.isnan(fill.get(act[1], np.nan)):
                apply_fill(b, act, fill[act[1]], d_next, cfg)
            if b.position:
                b.position["days"] += 1
            if check_death(b, fill, d_next, cfg):
                events.append(f"{d_next}: {b.id} ran out of money")
            if record:
                b.history.append([d_next, round(b.equity(fill), 4)])
        if monthly and dates[t + 1].month != dates[t].month:
            pool, ev = monthly_cycle(bots, pool, fill, d_next, rng, cfg, universe)
            events += [f"{d_next}: {e}" for e in ev]
    return pool, events


def robust_score(endings: list[float], start_money: float) -> float:
    """Reward bots that do well in MOST periods, not one lucky stretch.
    Typical (median) ending balance, nudged up by how often it made money.
    Sitting in cash is allowed: it keeps half credit for its $20."""
    if not endings:
        return 0.0
    wins = sum(e > start_money * 1.01 for e in endings) / len(endings)
    return float(np.median(endings)) * (0.5 + 0.5 * wins)


def fitness(genome: dict, prices, cache, cfg, starts: list[int], w: int, news=None) -> float:
    """Run the bot from $20 in each window; dead = $0."""
    endings = []
    for s in starts:
        b = Bot(id="x", genome=genome, cash=cfg["starting_money_per_bot"], born="")
        run_bots([b], prices, cache, cfg, s, min(s + w, len(prices)), news=news)
        last = dict(zip(prices.columns, prices.iloc[min(s + w, len(prices)) - 1]))
        endings.append(b.equity(last) if b.alive else 0.0)
    return robust_score(endings, cfg["starting_money_per_bot"])


def _different(g, chosen):
    """Different strategy, or same strategy but clearly different settings/assets."""
    for c in chosen:
        if g["strategy"] != c["strategy"]:
            continue
        a, b = set(g["assets"]), set(c["assets"])
        jac = len(a & b) / max(1, len(a | b))
        lb_gap = abs(g["lookback"] - c["lookback"]) / max(g["lookback"], c["lookback"])
        if jac > 0.6 and lb_gap < 0.4 and g.get("news_mode") == c.get("news_mode"):
            return False
    return True


def train(cfg: dict, prices: pd.DataFrame, log=print, news_z: pd.Series | None = None):
    """Harder genetic training.

    1. LEARN on 2016-2021: every generation, each bot is tested on many random
       6-month windows (bull runs, the 2018 drop, the 2020 crash...). The score
       rewards doing well in most windows, not one lucky one.
    2. PICK on 2022-2023 (never used for learning): the finalists are re-scored
       on four half-year periods and the best DIFFERENT bots are chosen.
    3. The real test (2024-now) happens afterwards in validate().
    """
    tr = cfg["training"]
    rng = random.Random(tr["seed"])
    uni = cfg["universe"]
    train_px = prices.loc[: cfg["train_end"]]
    news = None if news_z is None else news_z.reindex(train_px.index).to_numpy()
    cache = ScoreCache(train_px)
    w = tr["window_days"]
    sel_i = int(train_px.index.searchsorted(pd.Timestamp(cfg["select_start"])))
    lo, hi = 200, sel_i - w - 1

    pop = [random_genome(rng, uni) for _ in range(tr["population"])]
    best_hist = []
    for gen in range(tr["generations"]):
        starts = [rng.randint(lo, hi) for _ in range(tr["windows_per_genome"])]
        scored = sorted(((fitness(g, train_px, cache, cfg, starts, w, news), g) for g in pop),
                        key=lambda x: x[0], reverse=True)
        best_hist.append(round(scored[0][0], 2))
        log(f"gen {gen + 1:>2}/{tr['generations']}  best {scored[0][0]:6.2f}  "
            f"median {scored[len(scored) // 2][0]:6.2f}  ({scored[0][1]['strategy']}, news {scored[0][1].get('news_mode')})")
        elite = [g for _, g in scored[: tr["elite"]]]
        pop = elite[:]
        while len(pop) < tr["population"]:
            r = rng.random()
            if r < 0.5:
                pop.append(mutate(rng.choice(elite), rng, uni))
            elif r < 0.8:
                a, b = rng.sample(elite, 2)
                pop.append(mutate(crossover(a, b, rng), rng, uni, 0.1))
            else:
                pop.append(random_genome(rng, uni))

    # finalists: best of the last generation on a big fresh set of learning windows
    starts = [rng.randint(lo, hi) for _ in range(tr["windows_per_genome"] * 2)]
    finalists = sorted(((fitness(g, train_px, cache, cfg, starts, w, news), g) for g in pop),
                       key=lambda x: x[0], reverse=True)[: tr["finalists"]]
    # the population tends to converge on one idea, so also train a small
    # separate group for each strategy and add its champion to the finalists
    for strat in STRATEGIES:
        group = [dict(random_genome(rng, uni), strategy=strat) for _ in range(20)]
        for _ in range(8):
            st = [rng.randint(lo, hi) for _ in range(tr["windows_per_genome"])]
            ranked = sorted(group, key=lambda g: fitness(g, train_px, cache, cfg, st, w, news), reverse=True)
            keep = ranked[:5]
            group = keep + [mutate(rng.choice(keep), rng, uni) for _ in range(15)]
            for g in group:
                g["strategy"] = strat
        champ = group[0]
        finalists.append((fitness(champ, train_px, cache, cfg, starts, w, news), champ))
    # selection on unseen 2022-2023 half-years
    n = len(train_px)
    half = (n - sel_i) // 4
    sel_starts = [sel_i + k * half for k in range(4)]
    picked = []
    for learn_score, g in finalists:
        sel = fitness(g, train_px, cache, cfg, sel_starts, half, news)
        picked.append((sel, learn_score, g))
    picked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    log("\nFinalists re-scored on 2022-2023 (not used for learning):")
    for sel, ls, g in picked[:6]:
        log(f"  pick {sel:6.2f}  learn {ls:6.2f}  {g['strategy']:<15} news {g.get('news_mode')}")
    ordered, chosen = [], []
    for sel, ls, g in picked:
        if _different(g, chosen):
            chosen.append(g)
            ordered.append((sel, g))
    ordered += [(sel, g) for sel, ls, g in picked if g not in chosen]
    return ordered, best_hist


def validate(cfg: dict, prices: pd.DataFrame, genomes: list[dict], seed: int = 1,
             news_z: pd.Series | None = None):
    """Run the real arena rules on data the bots never trained on."""
    rng = random.Random(seed)
    start_date = pd.Timestamp(cfg["validate_start"])
    start = int(prices.index.searchsorted(start_date))
    cache = ScoreCache(prices)
    first = str(prices.index[start].date())
    bots = [Bot(id=new_id(rng), genome=g, cash=cfg["starting_money_per_bot"], born=first)
            for g in genomes[: cfg["starting_bots"]]]
    news = None if news_z is None else news_z.reindex(prices.index).to_numpy()
    pool, events = run_bots(bots, prices, cache, cfg, start, len(prices), rng=rng,
                            monthly=True, universe=cfg["universe"], record=True, news=news)
    last = dict(zip(prices.columns, prices.iloc[-1]))
    # benchmark: $20 per bot just holding SPY
    spy = prices["SPY"].iloc[start:]
    bench = cfg["starting_money_per_bot"] * cfg["starting_bots"] * spy.iloc[-1] / spy.iloc[0]
    return bots, pool, events, last, round(float(bench), 2)
