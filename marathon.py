"""Marathon training: hours of survival rounds in randomly generated worlds.

    python marathon.py --budget-hours 5.5 --total-hours 24
    python marathon.py --restart        # throw away progress and start over

Progress is saved in state/marathon.json, so several GitHub runs in a row
(each up to ~5.5h) add up to the full 24 hours. When the total is reached,
the population is tested on REAL data it never saw, and released only if it
beats the bots that are running now.
"""
import argparse
import json
import os
import subprocess
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arena import report
from arena.engine import Bot, crossover, index_holders, mutate, new_id, random_genome
from arena.news import news_signal
from arena.sim import (ScoreCache, download_prices, load_prices, membership_mask, record_world, select_from,
                       survival_scores, validate)
from arena.synth import make_world

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "state" / "marathon.json"


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _git(*args):
    return subprocess.run(["git", "-c", "user.name=bot-arena", "-c", "user.email=bot-arena@users.noreply.github.com",
                           *args], cwd=ROOT, capture_output=True, text=True)


def publish_progress(ck, pop):
    """Save progress, rebuild the office page and push, so the website updates
    while training is still going (pushing only happens on GitHub)."""
    from arena import office
    ck["top"] = pop[:8]
    CKPT.write_text(json.dumps(ck))
    on_github = bool(os.environ.get("GITHUB_ACTIONS"))
    if on_github:  # get the latest live bots before drawing the office
        _git("fetch", "-q", "origin", "main")
        _git("checkout", "origin/main", "--", "state/arena.json", "state/simulation.json", "state/training.json")
    try:
        arena_file = ROOT / "state" / "arena.json"
        live = json.loads(arena_file.read_text()) if arena_file.exists() else None
        office.build(live, marathon=ck)
    except Exception as e:
        print(f"office rebuild skipped: {e}")
    if not on_github:
        return
    _git("add", "state/marathon.json", "docs/office.html")
    c = _git("commit", "-q", "-m", f"Marathon progress {ck['hours_done']:.1f}h")
    if c.returncode != 0:
        print(f"commit skipped: {(c.stderr or c.stdout).strip()[:200]}")
    r = _git("pull", "-q", "--rebase", "--autostash", "-X", "theirs", "origin", "main")
    if r.returncode == 0:
        r = _git("push", "-q", "origin", "HEAD:main")
    if r.returncode != 0:
        _git("rebase", "--abort")
        print(f"push skipped: {r.stderr.strip()[:200]}")
    else:
        print(f"website updated ({ck['hours_done']:.1f}h)")


def evolve(pop, prices, news, cfg, rng, gens, log, mask=None):
    tr = cfg["training"]
    uni = cfg["universe"]
    w = min(tr["window_days"], len(prices) - 230)
    cache = ScoreCache(prices, mask)
    best = 0.0
    for _ in range(gens):
        sc = survival_scores(pop, prices, cache, cfg, tr["windows_per_genome"], w, 200,
                             len(prices) - w - 1, rng, news)
        ranked = [g for _, g in sorted(zip(sc, pop), key=lambda x: x[0], reverse=True)]
        best = max(sc)
        elite = ranked[: tr["elite"]]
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
    return pop, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=5.5, help="time for THIS run")
    ap.add_argument("--total-hours", type=float, default=24.0)
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-release", action="store_true")
    args = ap.parse_args()

    cfg = json.loads((ROOT / "config.json").read_text())
    from arena import universe as _uni
    cfg = _uni.resolve(cfg)
    prices = load_prices() if args.offline else download_prices(cfg, save=False)
    news_z_all = news_signal(prices.index)
    learn_px = prices.loc[: cfg["select_start"]].iloc[:-1]
    learn_news = news_z_all.reindex(learn_px.index).to_numpy()
    learn_mask = membership_mask(learn_px, cfg)

    if CKPT.exists() and not args.restart:
        ck = json.loads(CKPT.read_text())
        if ck.get("finished"):
            print("Last marathon already finished. Use --restart for a new one.")
            return
    else:
        ck = {"started": now(), "hours_done": 0.0, "worlds": 0, "real_rounds": 0,
              "generations": 0, "events_seen": 0, "population": None, "log": [],
              "total_hours": args.total_hours, "finished": False}
    ck["total_hours"] = args.total_hours
    rng = random.Random()
    nrng = np.random.default_rng()
    pop = ck["population"] or (index_holders() + [random_genome(rng, cfg["universe"])
                                                  for _ in range(cfg["training"]["population"] - len(index_holders()))])
    if ck["population"] and not ck.get("seeded_index"):  # add index holders to a running marathon once
        pop = pop[: len(pop) - len(index_holders())] + index_holders()
        ck["seeded_index"] = True
    # seed with the current live bots so the marathon starts from the best we have
    arena_file = ROOT / "state" / "arena.json"
    if not ck["population"] and arena_file.exists():
        live = [b["genome"] for b in json.loads(arena_file.read_text())["bots"] if b.get("alive")]
        pop = live + pop[: len(pop) - len(live)]

    t0 = time.time()
    remaining_total = args.total_hours - ck["hours_done"]
    budget = min(args.budget_hours, remaining_total) * 3600
    last_save = time.time()
    print(f"Marathon: {ck['hours_done']:.1f}/{args.total_hours}h done, this run up to {budget / 3600:.1f}h")

    best_window = 0.0
    while time.time() - t0 < budget:
        if rng.random() < 0.25:  # stay grounded in real history now and then
            pop, best = evolve(pop, learn_px, learn_news, cfg, rng, 2, print, mask=learn_mask)
            ck["real_rounds"] += 1
            ck["generations"] += 2
            msg = f"real 2016-2021 round: best {best:.2f} months"
        else:
            world, wnews, events = make_world(learn_px, nrng, days=int(nrng.integers(600, 1100)))
            pop, best = evolve(pop, world, wnews.to_numpy(), cfg, rng, 3, print)
            ck["worlds"] += 1
            ck["generations"] += 3
            ck["events_seen"] += len(events)
            msg = f"world #{ck['worlds']} ({len(events)} events, e.g. {events[0] if events else 'calm'}): best {best:.2f} months"
        print(msg)
        best_window = max(best_window, best)
        ck["log"] = (ck["log"] + [f"{now()} {msg}"])[-300:]
        ck.setdefault("progress", [])
        if time.time() - last_save > 600:  # checkpoint + update the website every 10 min
            ck["population"] = pop
            ck["hours_done"] = round(ck["hours_done"] + (time.time() - last_save) / 3600, 3)
            last_save = time.time()
            ck["progress"] = (ck["progress"] + [[now(), ck["hours_done"], ck["worlds"], ck["events_seen"],
                                                 round(best_window, 2)]])[-600:]
            best_window = 0.0
            ck["updated"] = now()
            try:  # a highlight reel of the current top 3 in a fresh random world, for the website
                rep = record_world(pop[:3], cfg, rng, learn_px, make_world)
                rep["label"] = f"World #{ck['worlds']} highlight at {ck['hours_done']:.1f}h"
                ck["replay"] = rep
            except Exception as e:
                print(f"highlight skipped: {e}")
            publish_progress(ck, pop)

    ck["population"] = pop
    ck["hours_done"] = round(ck["hours_done"] + (time.time() - last_save) / 3600, 3)
    ck["updated"] = now()
    done = ck["hours_done"] >= args.total_hours - 0.05
    print(f"\nWorlds: {ck['worlds']}  real rounds: {ck['real_rounds']}  generations: {ck['generations']}  "
          f"random events survived: {ck['events_seen']}  hours: {ck['hours_done']:.2f}")

    if done:
        ck["finished"] = True
        train_px = prices.loc[: cfg["train_end"]]
        cache = ScoreCache(train_px, membership_mask(train_px, cfg))
        tnews = news_z_all.reindex(train_px.index).to_numpy()
        ordered = select_from(pop, cfg, train_px, cache, tnews, rng)
        top = [g for _, g in ordered]
        bots, pool, events, last, bench = validate(cfg, prices, top, news_z=news_z_all)
        money_in = cfg["starting_money_per_bot"] * cfg["starting_bots"]
        total = sum(b.equity(last) for b in bots if b.alive) + pool
        tp = ROOT / "state" / "training.json"
        current = json.loads(tp.read_text())["validation"]["final_total"] if tp.exists() else 0
        ck["result"] = {"test_total": round(total, 2), "current_bots_test_total": current,
                        "spy_benchmark": bench, "money_in": money_in}
        print(f"Real test (unseen 2024-now): ${money_in:.0f} -> ${total:.2f}   "
              f"current bots: ${current:.2f}   SPY: ${bench:.2f}")
        live_now = False
        if arena_file.exists():
            cur = json.loads(arena_file.read_text())
            live_now = cur.get("mode") == "alpaca_live" or any(
                b.get("alive") and (b.get("positions") or b.get("position")) for b in cur["bots"]) and cur.get("mode") != "dryrun"
        if total > current and live_now:
            (ROOT / "state" / "candidates.json").write_text(json.dumps(
                {"saved": now(), "test_total": round(total, 2), "genomes": top[:10]}, indent=1))
            ck["released"] = False
            print("Better, but the arena is trading with an account -> saved to state/candidates.json "
                  "instead of replacing bots that hold real positions.")
        elif total > current and not args.no_release:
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
                     "events": [f"{today}: marathon-trained bots released ({ck['worlds']} random worlds, "
                                f"{ck['events_seen']} random events)"], "last_prices": {}}
            arena_file.write_text(json.dumps(state, indent=1))
            training = {"trained_at": now(), "train_period": f"marathon: {ck['worlds']} random worlds + real 2016-2021, pick on {cfg['select_start']} to {cfg['train_end']}",
                        "test_period": f"{cfg['validate_start']} to {prices.index[-1].date()}",
                        "best_by_generation": [], "top_genomes": [{"fitness": round(f, 2), "genome": g} for f, g in ordered],
                        "validation": {"money_in": money_in, "final_total": round(total, 2), "spy_benchmark": bench,
                                       "born": len(bots) - cfg["starting_bots"], "died": sum(not b.alive for b in bots),
                                       "events": events[-200:]}}
            tp.write_text(json.dumps(training, indent=1))
            sim_state = {"mode": "practice", "updated": now(), "started": cfg["validate_start"], "pool": pool,
                         "money_in": money_in, "bots": [b.to_dict() for b in bots], "events": events,
                         "last_prices": {k: float(v) for k, v in last.items()}}
            (ROOT / "state" / "simulation.json").write_text(json.dumps(sim_state))
            from arena import trust
            trust.save(trust.evaluate(state, prices["SPY"]))
            report.build(state, training)
            ck["released"] = True
            print("Better than the current bots -> released.")
        else:
            ck["released"] = False
            print("Not better than the current bots -> kept the current ones.")
    if done and ck.get("result"):
        try:
            from arena import notify
            r = ck["result"]
            notify.send("Bot Arena: marathon finished",
                        f"{ck['worlds']:,} random worlds, {ck['events_seen']:,} random events.\n"
                        f"Real test: $60 -> ${r['test_total']:.2f} (current bots ${r['current_bots_test_total']:.2f}, "
                        f"S&P 500 ${r['spy_benchmark']:.2f}).\n"
                        + ("New bots released!" if ck.get("released") else "Kept the current bots."), tags="trophy")
        except Exception as e:
            print(f"notification skipped: {e}")
    ck["top"] = pop[:8]
    CKPT.write_text(json.dumps(ck))
    try:
        from arena import office
        office.build(json.loads(arena_file.read_text()) if arena_file.exists() else None, marathon=ck)
    except Exception as e:
        print(f"office rebuild skipped: {e}")
    Path(ROOT / "marathon_done.txt").write_text("yes" if done else "no")


if __name__ == "__main__":
    main()
