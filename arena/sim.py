"""Simulator: train bots on real historical prices, then test the arena rules."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import (Bot, apply_fill, check_death, crossover, decide, monthly_cycle, mutate,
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
             monthly: bool = False, universe=None, record=False, pool: float = 0.0):
    """Step bots day by day from index start to end. Signals use today's close;
    trades fill at the NEXT day's close (no peeking)."""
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
            act = decide(b, sc, today, cfg)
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


def fitness(genome: dict, prices, cache, cfg, rng: random.Random) -> float:
    """Average ending balance from $20 across several random 1-year windows."""
    tr = cfg["training"]
    n = len(prices)
    w = tr["window_days"]
    total = 0.0
    for _ in range(tr["windows_per_genome"]):
        s = rng.randint(200, n - w - 1)  # leave room for long lookbacks
        b = Bot(id="x", genome=genome, cash=cfg["starting_money_per_bot"], born="")
        run_bots([b], prices, cache, cfg, s, s + w)
        last = dict(zip(prices.columns, prices.iloc[s + w - 1]))
        total += b.equity(last) if b.alive else 0.0
    return total / tr["windows_per_genome"]


def train(cfg: dict, prices: pd.DataFrame, log=print):
    """Genetic training on the training period only."""
    tr = cfg["training"]
    rng = random.Random(tr["seed"])
    uni = cfg["universe"]
    train_px = prices.loc[: cfg["train_end"]]
    cache = ScoreCache(train_px)
    pop = [random_genome(rng, uni) for _ in range(tr["population"])]
    best_hist = []
    for gen in range(tr["generations"]):
        # same windows for everyone in a generation = fair race
        seed = rng.randint(0, 10**9)
        scored = sorted(((fitness(g, train_px, cache, cfg, random.Random(seed)), g) for g in pop),
                        key=lambda x: x[0], reverse=True)
        best_hist.append(round(scored[0][0], 2))
        log(f"gen {gen + 1:>2}/{tr['generations']}  best ${scored[0][0]:.2f}  "
            f"median ${scored[len(scored) // 2][0]:.2f}  ({scored[0][1]['strategy']})")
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
    # final ranking with fresh windows to reduce luck
    final_rng_seed = rng.randint(0, 10**9)
    final = sorted(((fitness(g, train_px, cache, cfg, random.Random(final_rng_seed)), g) for g in elite),
                   key=lambda x: x[0], reverse=True)
    return final, best_hist


def validate(cfg: dict, prices: pd.DataFrame, genomes: list[dict], seed: int = 1):
    """Run the real arena rules on data the bots never trained on."""
    rng = random.Random(seed)
    start_date = pd.Timestamp(cfg["validate_start"])
    start = int(prices.index.searchsorted(start_date))
    cache = ScoreCache(prices)
    first = str(prices.index[start].date())
    bots = [Bot(id=new_id(rng), genome=g, cash=cfg["starting_money_per_bot"], born=first)
            for g in genomes[: cfg["starting_bots"]]]
    pool, events = run_bots(bots, prices, cache, cfg, start, len(prices), rng=rng,
                            monthly=True, universe=cfg["universe"], record=True)
    last = dict(zip(prices.columns, prices.iloc[-1]))
    # benchmark: $20 per bot just holding SPY
    spy = prices["SPY"].iloc[start:]
    bench = cfg["starting_money_per_bot"] * cfg["starting_bots"] * spy.iloc[-1] / spy.iloc[0]
    return bots, pool, events, last, round(float(bench), 2)
