"""Random-world generator: makes brand-new fake market histories to train on.

Each world starts from REAL behaviour (it reshuffles chunks of real daily
moves, so assets still move together like they really do), then throws random
events at it: crashes, rallies, sector shocks, wild-swing periods, flash
crashes, and news shocks. Bots can't memorise these worlds - they have to
learn rules that survive surprises.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ["crash", "rally", "sector_shock", "vol_spike", "flash_crash", "news_shock", "bear_grind"]


def make_world(real_prices: pd.DataFrame, rng: np.random.Generator, days: int = 800,
               events_per_year: float = 4.0, crypto_cols: list[str] | None = None):
    """Return (prices DataFrame, news_z Series, list of event descriptions)."""
    rets = np.log(real_prices).diff().iloc[1:].to_numpy()
    rets = np.where(np.isnan(rets), 0.0, rets)
    n_real, n_assets = rets.shape
    cols = list(real_prices.columns)
    crypto = np.array([c in (crypto_cols or []) or c.endswith("-USD") for c in cols])

    # 1) block bootstrap: stitch together random 5-40 day chunks of real history
    out = np.zeros((days, n_assets))
    i = 0
    while i < days:
        L = int(rng.integers(5, 41))
        s = int(rng.integers(0, n_real - L))
        take = min(L, days - i)
        out[i:i + take] = rets[s:s + take]
        i += take
    # random overall mood for this world: drift up, down, or flat
    out += rng.normal(0.0, 0.0004)

    # 2) news mood: mostly noise, loosely tied to the market, with its own shocks
    mkt = out[:, :max(1, n_assets // 2)].mean(axis=1)
    news = np.zeros(days)
    for t in range(1, days):
        news[t] = 0.85 * news[t - 1] + 0.4 * rng.normal() + rng.uniform(-8, 8) * mkt[t - 1]

    # 3) random events
    events = []
    n_events = rng.poisson(events_per_year * days / 252)
    for _ in range(n_events):
        kind = EVENT_TYPES[int(rng.integers(0, len(EVENT_TYPES)))]
        t = int(rng.integers(30, days - 30))
        if kind == "crash":
            depth = rng.uniform(0.10, 0.40)
            L = int(rng.integers(5, 40))
            hit = np.full(n_assets, depth) * rng.uniform(0.6, 1.2, n_assets)
            hit[crypto] *= rng.uniform(1.3, 2.0)
            out[t:t + L] += np.log(1 - np.clip(hit, 0, 0.9)) / L
            news[t:t + L] -= rng.uniform(1.5, 3.5)
            events.append(f"day {t}: market crash ~{depth:.0%} over {L} days")
        elif kind == "rally":
            gain = rng.uniform(0.10, 0.50)
            L = int(rng.integers(15, 80))
            boost = np.full(n_assets, gain) * rng.uniform(0.5, 1.3, n_assets)
            boost[crypto] *= rng.uniform(1.2, 2.5)
            out[t:t + L] += np.log(1 + boost) / L
            news[t:t + L] += rng.uniform(0.5, 2.0)
            events.append(f"day {t}: rally ~{gain:.0%} over {L} days")
        elif kind == "sector_shock":
            k = int(rng.integers(0, n_assets))
            move = rng.choice([-1, 1]) * rng.uniform(0.15, 0.60)
            L = int(rng.integers(1, 10))
            out[t:t + L, k] += np.log(1 + move) / L
            events.append(f"day {t}: {cols[k]} shock {move:+.0%}")
        elif kind == "vol_spike":
            L = int(rng.integers(10, 60))
            out[t:t + L] *= rng.uniform(2.0, 4.0)
            events.append(f"day {t}: wild swings for {L} days")
        elif kind == "flash_crash":
            drop = rng.uniform(0.08, 0.25)
            out[t] += np.log(1 - drop)
            out[t + 1:t + 4] += -np.log(1 - drop) * rng.uniform(0.6, 1.0) / 3  # mostly bounces back
            news[t] -= 2.0
            events.append(f"day {t}: flash crash -{drop:.0%} then rebound")
        elif kind == "news_shock":
            # big headline; the market may react, ignore it, or react the OPPOSITE way, maybe late
            sign = rng.choice([-1, 1])
            news[t:t + 5] += sign * rng.uniform(2.0, 4.0)
            react = rng.choice([1, 1, 0, -1]) * sign * rng.uniform(0.03, 0.15)
            lag = int(rng.integers(0, 6))
            out[t + lag:t + lag + 3] += np.log(1 + react) / 3
            events.append(f"day {t}: news shock ({'good' if sign > 0 else 'bad'}), market reaction {react:+.0%} after {lag}d")
        elif kind == "bear_grind":
            L = int(rng.integers(60, 200))
            out[t:t + L] += np.log(1 - rng.uniform(0.15, 0.45)) / L
            news[t:t + L] -= 0.7
            events.append(f"day {t}: slow bear market over {L} days")

    out = np.clip(out, -0.6, 0.6)
    start = real_prices.ffill().bfill().iloc[-1].to_numpy() * rng.uniform(0.5, 1.5, n_assets)
    px = start * np.exp(np.cumsum(out, axis=0))
    idx = pd.bdate_range("2030-01-01", periods=days)  # fake future dates, never confused with real
    prices = pd.DataFrame(px, index=idx, columns=cols)
    nz = pd.Series(news, index=idx)
    nz = (nz - nz.rolling(63, min_periods=20).mean()) / nz.rolling(63, min_periods=20).std()
    return prices, nz, events
