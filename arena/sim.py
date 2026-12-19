"""Simulator: train bots on real historical prices, then test the arena rules."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import (STRATEGIES, Bot, apply_fill, index_holders, check_death, crossover, decide, monthly_cycle, mutate,
                     new_id, random_genome, score_frame)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "prices.csv"


# ------------------------------------------------------------------ data ----

def download_prices(cfg: dict, save: bool = True) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(cfg["universe"], start=cfg["data_start"], auto_adjust=True,
                     progress=False, threads=True)["Close"]
    df = df.reindex(columns=cfg["universe"])  # tickers that failed to download stay empty
    df = df.dropna(axis=1, how="all")
    df = df[df.index.day_of_week < 5]          # weekdays only (stocks + crypto line up)
    df = df.ffill(limit=3)
    if save:
        DATA.parent.mkdir(exist_ok=True)
        df.to_csv(DATA)
        try:
            download_indicators(cfg["data_start"])
        except Exception as e:
            print(f"indicators skipped: {e}")
    return df


IND = ROOT / "data" / "indicators.csv"


def download_indicators(start: str) -> pd.DataFrame:
    """Market mood gauges (not tradable): VIX fear index, 10-year interest rate, US dollar index."""
    import yfinance as yf
    df = yf.download(["^VIX", "^TNX", "DX-Y.NYB"], start=start, auto_adjust=True, progress=False)["Close"]
    df.to_csv(IND)
    return df


def load_indicators() -> pd.DataFrame:
    return pd.read_csv(IND, index_col=0, parse_dates=True) if IND.exists() else pd.DataFrame()


def load_prices() -> pd.DataFrame:
    return pd.read_csv(DATA, index_col=0, parse_dates=True)


# --------------------------------------------------------------- backtest ---

def market_weather(prices: pd.DataFrame) -> np.ndarray:
    """True on days the S&P 500 (SPY) is above its 200-day average."""
    if "SPY" not in prices:
        return np.ones(len(prices), dtype=bool)
    spy = prices["SPY"]
    ma = spy.rolling(200, min_periods=120).mean()
    return ((spy > ma) | ma.isna()).to_numpy()


class RowView:
    """A fast, dict-like view of one day's numbers (prices or scores) for every asset.
    Avoids building a dict of hundreds of assets for every bot every day."""
    __slots__ = ("arr", "idx", "cols")
    _ids_cache: dict = {}

    def __init__(self, arr, idx, cols):
        self.arr, self.idx, self.cols = arr, idx, cols

    def get(self, k, d=float("nan")):
        i = self.idx.get(k)
        return d if i is None else float(self.arr[i])

    def __getitem__(self, k):
        return float(self.arr[self.idx[k]])

    def __contains__(self, k):
        return k in self.idx

    def keys(self):
        return self.cols

    def items(self):
        return zip(self.cols, self.arr)

    def top_of(self, assets, prices: "RowView", k: int):
        """Up to k assets with the highest positive scores that also have a price."""
        key = (id(self.idx), tuple(assets))
        ids = RowView._ids_cache.get(key)
        if ids is None:
            ids = np.array([self.idx[a] for a in assets if a in self.idx], dtype=int)
            if len(RowView._ids_cache) > 20000:
                RowView._ids_cache.clear()
            RowView._ids_cache[key] = ids
        if not len(ids):
            return []
        v = self.arr[ids]
        ok = (v > 0) & ~np.isnan(v) & ~np.isnan(prices.arr[ids])
        if not ok.any():
            return []
        vv = np.where(ok, v, -np.inf)
        k = min(k, int(ok.sum()))
        top = np.argpartition(-vv, k - 1)[:k] if k < len(vv) else np.arange(len(vv))
        top = top[np.argsort(-vv[top])]
        return [self.cols[ids[j]] for j in top if ok[j]]

    def best_of(self, assets, prices: "RowView"):
        """The asset with the highest positive score that also has a price, or None."""
        key = (id(self.idx), tuple(assets))
        ids = RowView._ids_cache.get(key)
        if ids is None:
            ids = np.array([self.idx[a] for a in assets if a in self.idx], dtype=int)
            if len(RowView._ids_cache) > 20000:
                RowView._ids_cache.clear()
            RowView._ids_cache[key] = ids
        if not len(ids):
            return None
        v = self.arr[ids]
        ok = (v > 0) & ~np.isnan(v) & ~np.isnan(prices.arr[ids])
        if not ok.any():
            return None
        j = ids[np.argmax(np.where(ok, v, -np.inf))]
        return self.cols[j]


def membership_mask(prices: pd.DataFrame, cfg: dict | None = None) -> np.ndarray | None:
    """Point-in-time honesty: on each past day, a company only counts if it was ACTUALLY
    in the S&P 500 that day. Core assets (funds, crypto, the starter stocks) always count.
    Stops replays from 'picking' companies that only joined the index after soaring."""
    from pathlib import Path
    f = ROOT / "data" / "sp500_membership.csv"
    if not f.exists() or (cfg is not None and not cfg.get("point_in_time", True)):
        return None
    core = set((cfg or {}).get("base_universe") or (cfg or {}).get("universe") or [])
    m = pd.read_csv(f)
    m["ticker"] = m["ticker"].str.replace(".", "-", regex=False)
    m["start_date"] = pd.to_datetime(m["start_date"])
    m["end_date"] = pd.to_datetime(m["end_date"]).fillna(pd.Timestamp("2100-01-01"))
    idx = prices.index
    mask = np.zeros(prices.shape, dtype=bool)
    groups = {t: g for t, g in m.groupby("ticker")}
    for j, c in enumerate(prices.columns):
        if c in core or c not in groups:
            mask[:, j] = c in core  # core always allowed; unknown non-core (e.g. Nasdaq-only) never in the past
            continue
        col = np.zeros(len(idx), dtype=bool)
        for _, r in groups[c].iterrows():
            col |= (idx >= r["start_date"]) & (idx <= r["end_date"])
        mask[:, j] = col
    return mask


class ScoreCache:
    def __init__(self, prices: pd.DataFrame, mask: np.ndarray | None = None):
        self.prices = prices
        self.cache: dict = {}
        self.weather = market_weather(prices)
        self.mask = mask  # point-in-time index membership (None = everything allowed)
        self.vol = prices.pct_change(fill_method=None).rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
        ind = load_indicators()
        if not ind.empty and "^VIX" in ind and len(prices) and prices.index[0].year < 2100 and prices.index[-1] <= ind.index[-1] + pd.Timedelta(days=10):
            self.vix = ind["^VIX"].reindex(prices.index, method="ffill").to_numpy()
        else:  # made-up worlds have no fear index
            self.vix = np.full(len(prices), np.nan)
        self.cols = list(prices.columns)
        self.idx = {c: i for i, c in enumerate(self.cols)}
        # memory guard: about 1.5 GB of cached signals at most, whatever the market size
        self.max_entries = max(40, int(1.5e9 / max(1, prices.shape[0] * prices.shape[1] * 4)))

    def get(self, g: dict) -> np.ndarray:
        key = (g["strategy"], g["lookback"], g["lookback2"], g["entry"])
        if g["strategy"] == "council":
            key = key + tuple((m["strategy"], m["lookback"], m["lookback2"], m["entry"]) for m in g.get("members", []))
        if key not in self.cache:
            if len(self.cache) >= self.max_entries:  # keep memory in check (clear BEFORE adding)
                self.cache.clear()
            arr = score_frame(self.prices, g).to_numpy(dtype=np.float32)
            if self.mask is not None:
                arr = np.where(self.mask, arr, np.nan).astype(np.float32)
            self.cache[key] = arr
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
    idx = cache.idx
    for t in range(start, end - 1):
        today = RowView(px[t], idx, cols)
        fill = RowView(px[t + 1], idx, cols)
        d_next = str(dates[t + 1].date())
        for b in bots:
            if not b.alive:
                continue
            sc = RowView(cache.get(b.genome)[t], idx, cols)
            taken = {p["symbol"] for o in bots if o is not b and o.alive for p in o.positions} if cfg.get("no_crowding") else None
            for act in decide(b, sc, today, cfg, None if news is None else news[t], bool(cache.weather[t]),
                              vols=RowView(cache.vol[t], idx, cols), fear=float(cache.vix[t]), taken=taken):
                if not np.isnan(fill.get(act[1], np.nan)):
                    apply_fill(b, act, fill[act[1]], d_next, cfg)
            for pos in b.positions:
                pos["days"] += 1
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


def _run_group(genomes, prices, cache, cfg, s, e, news):
    """Mini arena: these bots compete from day s to e. At every month end the
    bot with the worst profit THAT MONTH is deleted. Returns a score per bot:
    months it stayed alive, plus a small bonus for money at the end."""
    cols = list(prices.columns)
    px = prices.to_numpy()
    dates = prices.index
    start_money = cfg["starting_money_per_bot"]
    bots = [Bot(id=str(i), genome=g, cash=start_money, born="") for i, g in enumerate(genomes)]
    months = [0] * len(bots)
    idx = cache.idx
    for t in range(s, e - 1):
        today = RowView(px[t], idx, cols)
        fill = RowView(px[t + 1], idx, cols)
        for b in bots:
            if not b.alive:
                continue
            sc = RowView(cache.get(b.genome)[t], idx, cols)
            taken = {p["symbol"] for o in bots if o is not b and o.alive for p in o.positions} if cfg.get("no_crowding") else None
            for act in decide(b, sc, today, cfg, None if news is None else news[t], bool(cache.weather[t]),
                              vols=RowView(cache.vol[t], idx, cols), fear=float(cache.vix[t]), taken=taken):
                if not np.isnan(fill.get(act[1], np.nan)):
                    apply_fill(b, act, fill[act[1]], "", cfg)
            for pos in b.positions:
                pos["days"] += 1
            check_death(b, fill, "", cfg)
        if dates[t + 1].month != dates[t].month:
            alive = [b for b in bots if b.alive]
            for b in alive:
                months[int(b.id)] += 1
            if len(alive) > 1:
                worst = min(alive, key=lambda b: b.equity(fill) / max(b.month_start, 0.01))
                worst.alive = False
            for b in bots:
                if b.alive:
                    b.month_start = b.equity(fill)
    last = dict(zip(cols, px[e - 1]))
    # bonus for beating "just hold the S&P 500" over the same stretch, penalty for trailing it
    spy_i = cols.index("SPY") if "SPY" in cols else None
    spy_ratio = (px[e - 1, spy_i] / px[s, spy_i]) if spy_i is not None and px[s, spy_i] > 0 else 1.0
    out = []
    for i, b in enumerate(bots):
        if b.alive:
            ratio = b.equity(last) / start_money
            out.append(months[i] + 0.25 * ratio + float(np.clip(4 * (ratio - spy_ratio), -2, 4)))
        else:
            out.append(months[i])
    return out


def survival_scores(genomes, prices, cache, cfg, rounds, w, lo, hi, rng, news=None, group=3):
    """Throw the bots into random groups of 3 for several rounds (each round is a
    random stretch of time). Score = average survival. This trains exactly for
    the real goal: don't be the worst at the end of the month."""
    totals = [0.0] * len(genomes)
    per = [[] for _ in genomes]  # every round's score, for the "robust" option
    idx = list(range(len(genomes)))
    for _ in range(rounds):
        rng.shuffle(idx)
        s = rng.randint(lo, hi)
        groups = [idx[i:i + group] for i in range(0, len(idx), group)]
        if len(groups) > 1 and len(groups[-1]) < 2:
            groups[-2] += groups.pop()
        for gidx in groups:
            res = _run_group([genomes[i] for i in gidx], prices, cache, cfg, s, s + w, news)
            for i, r in zip(gidx, res):
                totals[i] += r
                per[i].append(r)
    q = cfg.get("robust_fitness")
    if q:  # judge each bot by a bad-but-typical round (e.g. 25th percentile), not its average:
        # rewards bots that do OK in most periods over bots that got lucky in a few
        return [float(np.percentile(p, 100 * q)) * 0.5 + (t / rounds) * 0.5 if p else 0.0
                for p, t in zip(per, totals)]
    return [t / rounds for t in totals]


def train(cfg: dict, prices: pd.DataFrame, log=print, news_z: pd.Series | None = None):
    """Survival training - the only goal is to live.

    1. LEARN on 2016-2021: every generation the bots are put in random groups
       of 3 for a year (several random years: bull runs, the 2018 drop, the
       2020 crash). Each month the bot with the worst monthly profit is deleted.
       Score = how many months it survived (+ a little for money at the end).
    2. PICK on 2022-2023 (never used for learning): finalists play more survival
       rounds there; the best DIFFERENT bots are chosen.
    3. The real test (2024-now) happens afterwards in validate().
    """
    tr = cfg["training"]
    rng = random.Random(tr["seed"])
    uni = cfg["universe"]
    train_px = prices.loc[: cfg["train_end"]]
    news = None if news_z is None else news_z.reindex(train_px.index).to_numpy()
    cache = ScoreCache(train_px, membership_mask(train_px, cfg))
    w = tr["window_days"]
    rounds = tr["windows_per_genome"]
    sel_i = int(train_px.index.searchsorted(pd.Timestamp(cfg["select_start"])))
    lo, hi = 200, sel_i - w - 1

    # "islands": several separate populations evolve on their own (different luck),
    # then their best bots compete together. Bots that only won by luck in one island
    # have to beat the winners of the others.
    best_hist = []
    merged = []
    n_islands = max(1, tr.get("islands", 1))
    for isl in range(n_islands):
        irng = rng if isl == 0 else random.Random(tr["seed"] * 1000 + isl)
        pop = index_holders() + [random_genome(irng, uni) for _ in range(tr["population"] - len(index_holders()))]
        for gen in range(tr["generations"]):
            sc = survival_scores(pop, train_px, cache, cfg, rounds, w, lo, hi, irng, news)
            scored = sorted(zip(sc, pop), key=lambda x: x[0], reverse=True)
            best_hist.append(round(scored[0][0], 2))
            log(f"island {isl + 1} gen {gen + 1:>2}/{tr['generations']}  best {scored[0][0]:5.2f} months  "
                f"median {scored[len(scored) // 2][0]:5.2f}  ({scored[0][1]['strategy']}, news {scored[0][1].get('news_mode')})")
            elite = [g for _, g in scored[: tr["elite"]]]
            pop = elite[:]
            while len(pop) < tr["population"]:
                r = irng.random()
                if r < 0.5:
                    pop.append(mutate(irng.choice(elite), irng, uni))
                elif r < 0.8:
                    a, b = irng.sample(elite, 2)
                    pop.append(mutate(crossover(a, b, irng), irng, uni, 0.1))
                else:
                    pop.append(random_genome(irng, uni))
        merged += pop[: max(tr["elite"], tr["population"] // n_islands)]
    pop = merged

    return select_from(pop, cfg, train_px, cache, news, rng, log), best_hist


def select_from(pop, cfg, train_px, cache, news, rng, log=print):
    """Shrink a trained population to finalists, then pick on unseen 2022-2023."""
    tr = cfg["training"]
    uni = cfg["universe"]
    w = tr["window_days"]
    rounds = tr["windows_per_genome"]
    sel_i = int(train_px.index.searchsorted(pd.Timestamp(cfg["select_start"])))
    lo, hi = 200, sel_i - w - 1
    # finalists from the main population + the champion of a small group per strategy
    sc = survival_scores(pop, train_px, cache, cfg, rounds * 2, w, lo, hi, rng, news)
    finalists = [g for _, g in sorted(zip(sc, pop), key=lambda x: x[0], reverse=True)[: tr["finalists"]]]
    for strat in STRATEGIES:
        group = [dict(random_genome(rng, uni), strategy=strat) for _ in range(18)]
        for _ in range(8):
            gs = survival_scores(group, train_px, cache, cfg, max(3, rounds // 2), w, lo, hi, rng, news)
            keep = [g for _, g in sorted(zip(gs, group), key=lambda x: x[0], reverse=True)[:6]]
            group = keep + [dict(mutate(rng.choice(keep), rng, uni), strategy=strat) for _ in range(12)]
        finalists.append(group[0])

    finalists += index_holders()
    # pick on unseen 2022-2023
    n = len(train_px)
    sel_w = min(w, n - sel_i - 2)
    sel = survival_scores(finalists, train_px, cache, cfg, rounds * 2, sel_w, sel_i,
                          n - sel_w - 1, rng, news)
    picked = sorted(zip(sel, finalists), key=lambda x: x[0], reverse=True)
    log("\nFinalists in survival rounds on 2022-2023 (not used for learning):")
    for s_, g in picked[:6]:
        log(f"  {s_:5.2f} months  {g['strategy']:<15} news {g.get('news_mode')}")
    ordered, chosen = [], []
    for s_, g in picked:
        if _different(g, chosen):
            chosen.append(g)
            ordered.append((s_, g))
    ordered += [(s_, g) for s_, g in picked if not any(g is c for c in chosen)]
    return ordered


def validate(cfg: dict, prices: pd.DataFrame, genomes: list[dict], seed: int = 1,
             news_z: pd.Series | None = None):
    """Run the real arena rules on data the bots never trained on."""
    rng = random.Random(seed)
    start_date = pd.Timestamp(cfg["validate_start"])
    start = int(prices.index.searchsorted(start_date))
    cache = ScoreCache(prices, membership_mask(prices, cfg))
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


def record_world(genomes, cfg, rng, real_prices, make_world_fn, days=320):
    """A short 'highlight reel' for the website: the given bots play one year in a
    brand-new random world under the real arena rules (monthly firing, kids, clones)."""
    import numpy as _np
    nrng = _np.random.default_rng(rng.randint(0, 10**9))
    world, wnews, events = make_world_fn(real_prices, nrng, days=days + 220)
    cache = ScoreCache(world)
    start = 210
    first = str(world.index[start].date())
    bots = [Bot(id=new_id(rng), genome=g, cash=cfg["starting_money_per_bot"], born=first) for g in genomes]
    pool, ev = run_bots(bots, world, cache, cfg, start, len(world), rng=rng, monthly=True,
                        universe=cfg["universe"], record=True, news=wnews.to_numpy())
    last = dict(zip(world.columns, world.iloc[-1]))
    world_events = []
    for e in events:  # "day N: ..." -> real date of that day
        try:
            d = int(e.split(":")[0].split()[1])
            if d >= start:
                world_events.append(f"{world.index[d].date()}: WORLD EVENT - {e.split(':', 1)[1].strip()}")
        except Exception:
            pass
    return {"mode": "training world", "started": first, "pool": pool,
            "money_in": cfg["starting_money_per_bot"] * len(genomes),
            "bots": [b.to_dict() for b in bots], "events": sorted(ev + world_events),
            "last_prices": {k: float(v) for k, v in last.items()},
            "world_events": len(world_events)}
