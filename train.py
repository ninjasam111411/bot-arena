"""Step 1: train bots in a simulation on real past prices, test them on
unseen recent data, and (optionally) release the best 3 into the live arena.

    python train.py                # train + test, show results
    python train.py --release      # ...and release the top bots
    python train.py --offline      # reuse data/prices.csv instead of downloading
"""
import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from arena import report
from arena.engine import Bot, new_id
from arena.news import news_signal
from arena.sim import download_prices, load_prices, train, validate

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an arena that is already running")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    cfg = json.loads((ROOT / "config.json").read_text())
    from arena import universe as _uni
    cfg = _uni.resolve(cfg)
    prices = load_prices() if args.offline else download_prices(cfg)
    print(f"Prices: {len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()}")

    news_z = news_signal(prices.index)
    have_news = int(news_z.notna().sum())
    print(f"News mood data: {have_news} days" + ("" if have_news else " (none yet - news genes stay neutral)"))

    final, best_hist = train(cfg, prices, news_z=news_z)
    top = [g for _, g in final]
    print("\nBots chosen for release (score = average months survived in groups of 3, max ~12):")
    for f, g in final[:cfg["starting_bots"]]:
        print(f"  {f:6.2f}  {g['strategy']:<15} lookback {g['lookback']:>3}  stop {g['stop_loss']:.0%}  "
              f"target {g['take_profit']:.0%}  {len(g['assets'])} assets  news {g.get('news_mode', 'off')}")

    bots, pool, events, last, bench = validate(cfg, prices, top, news_z=news_z)
    money_in = cfg["starting_money_per_bot"] * cfg["starting_bots"]
    final_total = sum(b.equity(last) for b in bots if b.alive) + pool
    print(f"\nTest on unseen data from {cfg['validate_start']}: ${money_in:.0f} -> ${final_total:.2f} "
          f"(holding SPY: ${bench:.2f})")
    print(f"Bots born: {len(bots) - cfg['starting_bots']}, died: {sum(not b.alive for b in bots)}")

    training = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "train_period": f"learn {prices.index[0].date()} to {cfg['select_start']}, pick on {cfg['select_start']} to {cfg['train_end']}",
        "news_days": have_news,
        "test_period": f"{cfg['validate_start']} to {prices.index[-1].date()}",
        "best_by_generation": best_hist,
        "top_genomes": [{"fitness": round(f, 2), "genome": g} for f, g in final],
        "validation": {"money_in": money_in, "final_total": round(final_total, 2),
                       "spy_benchmark": bench, "born": len(bots) - cfg["starting_bots"],
                       "died": sum(not b.alive for b in bots), "events": events[-200:]},
    }
    (ROOT / "state").mkdir(exist_ok=True)
    (ROOT / "state" / "training.json").write_text(json.dumps(training, indent=1))

    # a preview page of the simulated test run
    sim_state = {"mode": "simulation test", "updated": training["trained_at"], "pool": pool,
                 "money_in": money_in, "bots": [b.to_dict() for b in bots], "events": events,
                 "last_prices": {k: float(v) for k, v in last.items()}}
    sim_state["started"] = cfg["validate_start"]
    (ROOT / "state" / "simulation.json").write_text(json.dumps(sim_state))
    from arena import trust
    live_state = json.loads((ROOT / "state" / "arena.json").read_text()) if (ROOT / "state" / "arena.json").exists() else None
    trust.save(trust.evaluate(live_state, prices["SPY"]))
    report.build(sim_state, training, ROOT / "docs" / "simulation.html")

    arena_file = ROOT / "state" / "arena.json"
    if args.release:
        cur = json.loads(arena_file.read_text()) if arena_file.exists() else {}
        if cur.get("mode") == "alpaca_live":
            print("\nThe arena is trading REAL money. Not replacing it automatically - "
                  "sell everything in Alpaca first, then set mode back to alpaca_paper to re-release.")
        elif arena_file.exists() and not args.force:
            print("\nAn arena is already running. Use --force to replace it.")
        else:
            rng = random.Random()
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            fresh = [Bot(id=new_id(rng), genome=g, cash=cfg["starting_money_per_bot"], born=today)
                     for g in top[: cfg["starting_bots"]]]
            if cfg.get("council", True):  # plus one "council" bot that follows the top bots' majority vote
                from arena.engine import make_council
                fresh.append(Bot(id=new_id(rng), genome=make_council(top[:5]), cash=cfg["starting_money_per_bot"], born=today))
            keep = []
            if arena_file.exists():  # bots marked "protected" keep their desks
                keep = [b for b in json.loads(arena_file.read_text())["bots"]
                        if b.get("alive") and b["genome"].get("protected")]
            state = {"mode": cfg["mode"], "started": today, "updated": today, "pool": 0.0,
                     "money_in": cfg["starting_money_per_bot"] * len(fresh) + 20.0 * len(keep), "last_month": None, "last_run": None,
                     "bots": [b.to_dict() for b in fresh] + keep,
                     "events": [f"{today}: released {', '.join(b.id for b in fresh)} with ${cfg['starting_money_per_bot']:.0f} each"],
                     "last_prices": {}}
            arena_file.write_text(json.dumps(state, indent=1))
            report.build(state, training)
            print(f"\nReleased {len(fresh)} bots into the arena ({cfg['mode']}).")


if __name__ == "__main__":
    main()
