"""Honest testing: walk-forward + monkey test.

Instead of one big test (easy to get lucky on), this slides through history:
  train only on data BEFORE a date -> trade the next 3 months -> step forward 3 months -> repeat.
Every 3-month stretch is truly unseen at the time, like real life. ~30 separate tests.

Each stretch also runs "monkey" teams: bots with random DNA, under the exact same rules.
If evolved bots can't beat random monkeys, their "skill" is just luck.

Point-in-time S&P 500 membership is used throughout, so no picking future winners.

    python walkforward.py              # full run (about an hour on GitHub)
    python walkforward.py --quick      # a few stretches, small training (for testing)
"""
import argparse
import copy
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arena.engine import Bot, new_id, random_genome
from arena.sim import ScoreCache, download_prices, load_prices, membership_mask, run_bots, train

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "state" / "walkforward.json"


def play(genomes, prices, cache, cfg, s, e, rng):
    """Run a team under the full arena rules from day s to e; return final total money."""
    first = str(prices.index[s].date())
    bots = [Bot(id=new_id(rng), genome=copy.deepcopy(g), cash=cfg["starting_money_per_bot"], born=first) for g in genomes]
    pool, _ = run_bots(bots, prices, cache, cfg, s, e, rng=rng, monthly=True, universe=cfg["universe"])
    last = {c: v for c, v in zip(prices.columns, prices.iloc[e - 1]) if v == v}
    return sum(b.equity(last) for b in bots if b.alive) + pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--step-months", type=int, default=3)
    ap.add_argument("--monkeys", type=int, default=5)
    args = ap.parse_args()

    cfg = json.loads((ROOT / "config.json").read_text())
    from arena import universe as _uni
    cfg = _uni.resolve(cfg)
    if os.environ.get("VARIANT"):  # e.g. VARIANT='{"no_crowding": true}' to test a rule change
        cfg.update(json.loads(os.environ["VARIANT"]))
        print("Testing variant:", os.environ["VARIANT"])
    prices = load_prices() if args.offline else download_prices(cfg)
    if args.offline:  # use every column we have prices for
        cfg = dict(cfg, base_universe=cfg.get("base_universe", cfg["universe"]), universe=list(prices.columns))
    tr = dict(cfg["training"], population=24 if args.quick else 30, generations=3 if args.quick else 8,
              windows_per_genome=3 if args.quick else 4, finalists=6 if args.quick else 8, elite=6, islands=1)
    full_cache = ScoreCache(prices, membership_mask(prices, cfg))
    money_in = cfg["starting_money_per_bot"] * cfg["starting_bots"]
    test_days = 63 * args.step_months // 3

    starts = pd.date_range("2019-01-01", prices.index[-1] - pd.Timedelta(days=95), freq=f"{args.step_months}MS")
    if args.quick:
        starts = starts[::6][:4]
    windows = []
    seed_shift = int(os.environ.get("SEED_SHIFT", "0"))  # repeat the whole test with different luck
    t0 = time.time()
    for k, T in enumerate(starts):
        s = int(prices.index.searchsorted(T))
        e = min(s + test_days, len(prices))
        if e - s < 20:
            continue
        wcfg = dict(cfg, training=dict(tr, seed=1000 + k + seed_shift),
                    train_end=str((prices.index[s - 1]).date()),
                    select_start=str((T - pd.DateOffset(years=1)).date()))
        ordered, _ = train(wcfg, prices.loc[: prices.index[s - 1]], log=lambda *_: None)
        top = [g for _, g in ordered[: cfg["starting_bots"]]]
        fixed = cfg.get("fixed_bots") or []  # research bots take the last seats on the team
        if fixed:
            from arena.engine import research_bots
            rb = research_bots(list(prices.columns))
            top = top[: max(0, len(top) - len(fixed))] + [copy.deepcopy(rb[n]) for n in fixed]
        rng = random.Random(k + seed_shift)
        bots_total = play(top, prices, full_cache, cfg, s, e, rng)
        monkeys = [play([random_genome(rng, cfg["universe"]) for _ in range(cfg["starting_bots"])],
                        prices, full_cache, cfg, s, e, rng) for _ in range(args.monkeys)]
        spy = float(prices["SPY"].iloc[e - 1] / prices["SPY"].iloc[s]) * money_in
        w = {"start": str(prices.index[s].date()), "end": str(prices.index[e - 1].date()),
             "bots": round(bots_total, 2), "monkeys": round(float(np.median(monkeys)), 2), "spy": round(spy, 2),
             "strategies": [g["strategy"] for g in top], "genomes": top}
        windows.append(w)
        print(f"{w['start']} -> {w['end']}: bots ${w['bots']:.2f}  monkeys ${w['monkeys']:.2f}  S&P ${w['spy']:.2f}  "
              f"({', '.join(w['strategies'])})  [{time.time() - t0:.0f}s]", flush=True)

    if not windows:
        print("No test windows.")
        return
    n = len(windows)
    beat_spy = sum(w["bots"] > w["spy"] for w in windows) / n
    beat_monkeys = sum(w["bots"] > w["monkeys"] for w in windows) / n
    excess = float(np.mean([(w["bots"] - w["spy"]) / money_in for w in windows]))
    growth = float(np.prod([w["bots"] / money_in for w in windows]))
    spy_growth = float(np.prod([w["spy"] / money_in for w in windows]))
    monkey_growth = float(np.prod([w["monkeys"] / money_in for w in windows]))
    summary = {"tests": n, "beat_spy_share": round(beat_spy, 3), "beat_monkeys_share": round(beat_monkeys, 3),
               "avg_excess_per_test": round(excess, 4), "bots_growth": round(growth, 3),
               "spy_growth": round(spy_growth, 3), "monkey_growth": round(monkey_growth, 3)}
    out = {"run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "quick": args.quick,
           "summary": summary, "windows": windows}
    if os.environ.get("EXP_NAME"):  # rule experiment: save separately, never replace the official result
        out["variant"] = os.environ.get("VARIANT", "{}")
        out["seed_shift"] = seed_shift
        exp = ROOT / "state" / "experiments" / f"{os.environ['EXP_NAME']}.json"
        exp.parent.mkdir(parents=True, exist_ok=True)
        exp.write_text(json.dumps(out, indent=1))
    elif not args.quick:
        OUT.write_text(json.dumps(out, indent=1))
    print("\nSUMMARY")
    print(f"  {n} unseen 3-month tests")
    print(f"  Beat the S&P 500 in {beat_spy:.0%} of them; beat random monkeys in {beat_monkeys:.0%}")
    print(f"  $1 compounded through every test: bots ${growth:.2f}, S&P 500 ${spy_growth:.2f}, monkeys ${monkey_growth:.2f}")


if __name__ == "__main__":
    main()
